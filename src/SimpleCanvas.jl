"""
	SimpleCanvas

A module for drawing to the screen pixel by pixel.

# Creating and closing
- `Canvas(M::AbstractMatrix)`: Creates a `Canvas` with the contents of the matrix `M`.
- `Canvas{T}(rows, cols)`: Creates a `Canvas` filled with zeros.
- `close(C::Canvas)`: Closes `C`, releasing its resources.

# Options
- `colormap!(C::Canvas, colormap::Function)`: Sets the color mapping function. See `?colormap!` for a list of predefined colormaps and how to define your own.
- `name!(C::Canvas, name)`: Sets the window name.
- `window_size!(C::Canvas, width, height)`: Sets the window size.
- `window_scale!(C::Canvas, scale)`: Scales the window.
- `target_fps!(C::Canvas, fps)`: Sets the target frames per second.
- `show_fps!(C::Canvas, show)`: Sets whether the frames per second are shown in the window title.
- `actual_fps(C::Canvas)`: Returns the actual frames per second.

# Examples
```julia
using SimpleCanvas
C = Canvas(zeros(600,800)); # C can be used as if it were a Matrix
C[101:200, 201:300] .= 1
```
"""
module SimpleCanvas

export Canvas
export colormap!, name!, window_size!, window_scale!
export target_fps!, show_fps!, actual_fps
export colormap_grayscale, colormap_wheel, colormap_blue_to_red
export colormap_rgb, colormap_identity, colormap_spy

using GLFW
using ModernGL
using LinearAlgebra

using Base.Threads

import Base: close
import Base: show
import Base: size, getindex, setindex!

include("Sprite.jl")
include("GLPrograms.jl")
import .GLPrograms

# Settings
default_fps = 60
default_diagnostic_level = 0
default_show_fps = true
default_name = "Simple Canvas"

# Developer Settings
max_time_fraction = 0.5 # Maximum fraction of the time spent on drawing if there is only a single thread
const DEBUGGING = false # for performance purposes made constant
debug(x...) = DEBUGGING && println("DEBUG: ", x...)

programs = nothing


"""
	Canvas(M::AbstractMatrix; kwargs...)
	Canvas{T}(M::AbstractMatrix; kwargs...)
	Canvas{T}(rows, cols; kwargs...)

A canvas for drawing to the screen pixel by pixel. A `Canvas{T}` is an `AbstractMatrix{T}` and can be used as if it were a `Matrix{T}`, while a window shows its contents.

The canvas is initialized with a copy of `M`, converted to element type `T` if specified. If the number of rows and columns is given instead, it is filled with zeros.

# Keyword arguments
- `width`, `height`: Size of the window. By default, every element of the canvas corresponds to one pixel.
- `name`: Name of the window.
- `colormap`: Function that determines the color of each element, see `colormap!`. The default depends on `T`.
- `fps`: Target frames per second.
- `show_fps`: Whether to show the frames per second in the window title.

# Examples
```julia
using SimpleCanvas
M = zeros(600, 800);
C = Canvas(M); # C can be used as if it were a Matrix
C[101:200, 201:300] .= 1; # Write in C to update the canvas. This does not change M.

C2 = Canvas{Float64}(60, 80; width=800, height=600, name="Enlarged");
```
"""
mutable struct Canvas{T} <: AbstractMatrix{T}
	# Core functionality
    m::Matrix{T}
	changed::Matrix{Bool} # which elements of m changed since their color in rgb was last calculated
	rgb::Array{UInt8, 3} # RGB matrix, calculated from m by the drawing task
	colormap::Function # T -> UInt8[3] 
    window # nothing once the canvas is closed
	window_lock::ReentrantLock # held while drawing and while destroying the window, such that these never overlap
	sprite

	# Tasks
	polling_task
	drawing_task
	drawing_cond # Condition for waking up the drawing task

	# Timing and update management
    last_update::UInt64 # last time that update!() was called (time at the start of the call)
	next_update::UInt64 # earliest next time that a call may yield to the drawing task. Only used if there is a single thread.
	@atomic update_pending::Bool # whether there is a change to m that is not uploaded to the GPU and thus not reflected on the canvas
	fps::Number # target frames per second under load
	E_Δt_iteration::Float64 # exponential moving average of the time between iterations
	@atomic framebuffer_size::Tuple{Int,Int} # (width, height) in pixels, kept up to date by the main thread, and is only read by the drawing task. The drawing task cannot read the actual window size directly, since that would require a GLFW call that is only allowed on the main thread. 

	# Additional functionality
	show_fps::Bool
	diagnostic_level::Int # 0: none, 1: uploads to GPU, 2: + redraws
	name::String

    # finalizing (releasing memory when canvas becomes inaccessible)
	# This only sets the fields. To create a working canvas with a window, use the constructors below.
    global function _new_canvas(::Type{T}, args...) where T
        C = new{T}(args...)
        finalizer(close, C)
    end
end

const open_canvases = Canvas[] # Only modified on the main thread

get_width(C::Canvas) = size(C.m)[2]
get_height(C::Canvas) = size(C.m)[1]

function Canvas{T}(M::AbstractMatrix; width::Integer=size(M,2), height::Integer=size(M,1), name::AbstractString=default_name, colormap::Function=default_colormap(T), fps::Real=default_fps, show_fps::Bool=default_show_fps) where T 
	debug("Creating canvas for matrix on thread $(Threads.threadid())")
	_check_fps(fps)
	m = Matrix{T}(M) # Ensures that the matrix is copied and stored in a contiguous block of memory
	rgb = zeros(UInt8, 3, size(m)...)
	drawing_cond = Threads.Condition()
    C = _new_canvas(T, m, fill(false, size(m)), rgb, colormap, nothing, ReentrantLock(), nothing,
		nothing, nothing, drawing_cond,
		0, 0, true, fps, 1/fps, (width, height),
		show_fps, default_diagnostic_level, name)
		
	# Create a window with an OpenGL context
	init_glfw()
	C.window = GLFW.CreateWindow(width, height, name)
	isnothing(C.window) && @error("Window or OpenGL context creation failed.")
	configure_window(C)
	framebuffer_size = GLFW.GetFramebufferSize(C.window)
	@atomic C.framebuffer_size = (framebuffer_size.width, framebuffer_size.height)
	configure_context(C)

	map_to_rgb!(C) # Initializes C.rgb
	C.sprite = Sprite(C.rgb) 
	detach_context() # Detach the OpenGL context from this thread
	
	# Create the polling task
	# Note: If we don't want the spawned Task to keep the canvas alive, we could use a WeakRef:
	# Cref = WeakRef(C) # This reference does not prevent the canvas from being garbage collected
	C.polling_task = @task polling_task(C)
	schedule(C.polling_task)
	C.drawing_task = spawn_drawing_task(C)
	push!(open_canvases, C)
    return C
end

Canvas(M::AbstractMatrix{T}; kwargs...) where T = Canvas{T}(M; kwargs...)
Canvas{T}(rows::Integer, cols::Integer; kwargs...) where T = Canvas{T}(zeros(T, rows, cols); kwargs...)

# The default deepcopy bypasses the constructors. It would create a second Canvas for the same window, without a finalizer.
Base.deepcopy_internal(C::Canvas, ::IdDict) = error("deepcopy of a Canvas is not supported. Use copy(C) to obtain a Matrix with the same contents as a Canvas C, or Canvas(C) for a new Canvas.")


###################
# Initializations #
###################

# Initializes GLFW library and sets the hints for the windows created next. Must be called from the main thread.
# This is called when creating a canvas: at the top level of the module it would only run during precompilation.
function init_glfw()
	GLFW.Init() || @error("GLFW failed to initialize")

	# Specify OpenGL version (Note: MacOSX supports at most OpenGL 4.1)
	GLFW.WindowHint(GLFW.CONTEXT_VERSION_MAJOR, 3);
	GLFW.WindowHint(GLFW.CONTEXT_VERSION_MINOR, 3);
	GLFW.WindowHint(GLFW.OPENGL_PROFILE, GLFW.OPENGL_CORE_PROFILE);
    GLFW.WindowHint(GLFW.OPENGL_FORWARD_COMPAT, GL_TRUE); # ? Supposedly needed for MacOSX
end

function reset_glfw()
    GLFW.Terminate()
    init_glfw()
end

# Detach the current OpenGL context from the calling thread
function detach_context()
	GLFW.MakeContextCurrent(GLFW.Window(C_NULL))
end

# Configures the GLFW window and sets the callback functions
# This does not require the openGL context 
function configure_window(C::Canvas)
	window = C.window

	# Callback functions
	error_callback(x...) = @error("$(C.name): GLFW Error callback:\n$x")
	key_callback(window, key, scancode, action, mods) = debug("$(C.name): Key action: $(key), $(scancode), $(action), $(mods)")
	mouse_button_callback(window, button, action, mods) = debug("$(C.name): Mouse button action: $(button), $(action), $(mods)")
	GLFW.SetErrorCallback(error_callback)
	GLFW.SetKeyCallback(window, key_callback)
	GLFW.SetMouseButtonCallback(window, mouse_button_callback)
	GLFW.SetFramebufferSizeCallback(window, make_framebuffer_size_callback(C))
end

# Configures the OpenGL context associated to the given window
# Requires that the context is available on the calling thread
function configure_context(C::Canvas)
	window = C.window
	width, height = get_width(C), get_height(C)

	GLFW.MakeContextCurrent(window) # Make the window's context current

	glViewport(0, 0, width, height)
	GLFW.SwapInterval(0) #Activate V-sync (not necessary since we are using sleep in the polling task)

    # Shader programs
	global programs = GLPrograms.generatePrograms() # Compile the shader programs
	glUseProgram(programs.sprite); glUniformMatrix3fv(programs.sprite_camLoc, 1, false, Matrix{Float32}(I,3,3)); # Set Camera values on the gpu

	gpu_allocate() # Allocate buffers on the GPU	
end

# TODO: Should probably move to Sprite.jl. It requires an OpenGL context though.
sprite_vao = UInt32(0)
sprite_vbo = UInt32(0)
function gpu_allocate()
	### sprite ###
	vaoP = UInt32[0] # Vertex Array Object
	glGenVertexArrays(1, vaoP)
	glBindVertexArray(vaoP[1])

	vboP = UInt32[0] # Vertex Buffer Object
	glGenBuffers(1,vboP)
	glBindBuffer(GL_ARRAY_BUFFER, vboP[1])

	#Specifiy the interpretation of the data
	glEnableVertexAttribArray(0)
	glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5*sizeof(Float32), Ptr{Nothing}(0))
	glEnableVertexAttribArray(1)
	glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5*sizeof(Float32), Ptr{Nothing}(3*sizeof(Float32)))

	global sprite_vao = vaoP[1]
	global sprite_vbo = vboP[1]
end

"""
	close(C::Canvas)

Closes the canvas `C`, releasing its resources. If called from another thread than the main thread, the canvas is closed as soon as the main thread is available.
"""
function close(C::Canvas)
	lock(C.window_lock) # Waits for the drawing task to finish the current draw
	try
		isnothing(C.window) && return
		GLFW.SetWindowShouldClose(C.window, true)
		Threads.threadid() == 1 || return # Only the main thread may destroy the window. The polling task will do so.
		GLFW.DestroyWindow(C.window) # Also destroys the OpenGL context and everything in it, such as the texture
		C.window = nothing
	finally
		unlock(C.window_lock)
	end
	filter!(c -> c !== C, open_canvases)
	try_notify(C.drawing_cond) # Lets the drawing task finish
	return
end

# Canvases that are still open when Julia exits must be closed before GLFW terminates, since the drawing tasks may still be using them.
# This is guaranteed because exit hooks run in reverse order, and the hook of GLFW.jl was registered earlier. 
__init__() = atexit(close_all)
function close_all()
	canvases = copy(open_canvases)
	isempty(canvases) && return
	foreach(close, canvases)
	# Give all tasks the time to finish. Without this, Julia crashed on exit if another thread was still writing to a canvas, apparently due to an unfinished sleep in mark_for_update.
	timedwait(() -> all(C -> istaskdone(C.drawing_task) && istaskdone(C.polling_task), canvases), 1.0; pollint=0.005)
	return
end

function make_framebuffer_size_callback(C::Canvas)
	function framebuffer_size_callback(window::GLFW.Window, width, height)
		debug("$(C.name) was resized to $width × $height")
		@atomic C.framebuffer_size = (width, height) # The polling task requests the redraw
		return
	end
	return framebuffer_size_callback
end


###############################
# General functions on Canvas #
###############################

show(io::IO, C::Canvas) = print(io, "$(typeof(C)) named '$(C.name)'", isnothing(C.window) ? " (closed)" : "")
show(io::IO, ::MIME"text/plain", C::Canvas) = show(io, C) # Used in the REPL. To display all matrix elements instead, use C.m. 

"""
	actual_fps(C::Canvas)

Returns the actual frames per second of `C`, rounded to the nearest `Int`. Note that `C` does not update when it isn't drawn to, so the actual frames per second will be lower than the target frames per second, and tends to `0` when `C` is idle.
"""
function actual_fps(C::Canvas)
	last_update = C.last_update 
	(time_ns() - last_update) < 5e9/C.fps || return 0 # idle for more than 5 frames
	E_Δt = C.E_Δt_iteration
	return round(Int, E_Δt == 0 ? C.fps : 1/E_Δt)
end


#########
# Tasks #
#########

# Notes:
# Two tasks are needed:
# 1. Main thread task (named polling_task)
# 	 All GLFW related tasks, such as window creation, handling, polling OS events etc 
#    Lightweight
# 2. Separate thread task (named drawing_task)
#    All openGL calls etc
#    Does the copying of the matrix to the GPU

# The reason is that GLFW window and OS related tasks must be done on the main thread, unless one is willing to sacrifice robustness and compatibility.

function polling_task(C::Canvas)
	debug("started polling task for $(C.name) on thread $(Threads.threadid())")
	framebuffer_size = @atomic(C.framebuffer_size) # size at the last requested redraw
	request_timer_resolution()
	try 
		while !isnothing(C.window) && !GLFW.WindowShouldClose(C.window)
			GLFW.PollEvents()
			if @atomic(C.framebuffer_size) != framebuffer_size # The window was resized, by the user or by window_size!
				framebuffer_size = @atomic C.framebuffer_size
				request_update(C)
			end
			if C.show_fps
				fps = actual_fps(C)
				GLFW.SetWindowTitle(C.window, "$(C.name) - $(fps) fps")
			else
				GLFW.SetWindowTitle(C.window, C.name)
			end
			sleep(1/C.fps)
		end
	catch e 
		@error("Polling task for $(C.name) closed by error:\n$e")
	finally
		debug("polling task closing $(C.name)")
		release_timer_resolution()
		close(C)
	end
	debug("polling task for $(C.name) finished")
end

# By default, Windows rounds sleeping times up to multiples of about 15.6ms, which would halve the frame rate and slow down the caller. While a canvas is open, we request a resolution of 1ms. Each request must be matched by a release.
function request_timer_resolution()
	Sys.iswindows() || return
	# Windows 11 ignores the request once the window is covered or minimized, unless the process opts out of that:
	# PROCESS_POWER_THROTTLING_STATE with Version = 1, ControlMask = IGNORE_TIMER_RESOLUTION (4), StateMask = 0 (off)
	# This fails without consequences on older versions of Windows.
	process = ccall((:GetCurrentProcess, "kernel32"), stdcall, Ptr{Cvoid}, ())
	ccall((:SetProcessInformation, "kernel32"), stdcall, Int32, (Ptr{Cvoid}, Int32, Ref{NTuple{3,UInt32}}, UInt32), process, 4, (0x00000001, 0x00000004, 0x00000000), 12)
	ccall((:timeBeginPeriod, "winmm"), stdcall, UInt32, (UInt32,), 1)
	return
end
release_timer_resolution() = (Sys.iswindows() && ccall((:timeEndPeriod, "winmm"), stdcall, UInt32, (UInt32,), 1); nothing)

# Spawns the drawing task in a thread pool that has a thread besides the main thread, if there is one. Otherwise, a busy main thread would prevent any drawing.
# Note: since Julia 1.12, the main thread is part of the interactive pool, which by default has no other threads.
function spawn_drawing_task(C::Canvas)
	main_is_interactive = Threads.threadpool(1) == :interactive
	if Threads.nthreads(:interactive) > (main_is_interactive ? 1 : 0)
		return Threads.@spawn :interactive drawing_task(C)
	else
		return Threads.@spawn :default drawing_task(C)
	end
end

# Whether the drawing task can run in parallel with the main thread, see spawn_drawing_task
drawing_task_has_own_thread() = Threads.nthreads(:default) + Threads.nthreads(:interactive) > 1

function drawing_task(C::Canvas)
	debug("started drawing task for $(C.name) on thread $(Threads.threadid())")

	α = 0.9 # Exponential moving average coefficient for Δt_iteration
	t_draw_last = time_ns()
	t_draw_next_min = t_draw_last # earliest time at which the next update may start

	try
		while true
			was_idle = wait_for_update(C) # Blocks until an update is pending or the window is closed. Returns whether it had to wait (for more meaningful fps calculation purposes, see below)
			isnothing(C.window) && break
			wait_until(t_draw_next_min) # Blocks until the earliest next update time is reached. This ensures that the target fps is not exceeded, even if the updates come faster than the target fps. This is the case under constant writing for example. 
			isnothing(C.window) && break

			t_draw = time_ns()
			Δt_iteration = 1e-9(t_draw - t_draw_last)
			if was_idle
				# If we had to wait for updates, we assume that the caller was busy doing other things. We could've redrawn the same canvas again, but that would be wasteful. Instead, we pretend we did, by setting Δt_iteration to the target time between iterations. This ensures that the exponential moving average of the fps is not affected by the caller's workload.
				Δt_iteration = min(Δt_iteration, 1/C.fps)
			end
			C.E_Δt_iteration = α*C.E_Δt_iteration + (1-α)*Δt_iteration
			t_draw_last = t_draw

			update_draw!(C)
			Δt_draw = time_ns() - t_draw
			debug("Drawing task for $(C.name): update_draw! in $(1e-9Δt_draw)s ($(round(Int,1e9/Δt_draw)) fps equivalent)")

			if !drawing_task_has_own_thread()
				# Drawing takes time away from the caller, so limit it to a fraction of the total time. 
				Δnext_update = max(1e9/C.fps, Δt_draw/max_time_fraction)
			else
				# Drawing has its own thread, so it can take as long as it wants. The caller will be able to update the canvas at the target fps.
				Δnext_update = 1e9/C.fps
			end
			t_draw_next_min = t_draw + round(UInt64, Δnext_update)
			C.next_update = t_draw_next_min
			yield() # in case both waits immediately return (i.e., draws take longer than a frame), such that any other task has a chance to run on this thread.
		end
	catch e 
		@error("Drawing task for $(C.name) closed by error:\n$e")
	end
	debug("drawing task for $(C.name) finished")
end

# Blocks the calling task until an update is pending or the window is closed. Returns whether it had to wait.
function wait_for_update(C::Canvas)
	was_idle = false
	lock(C.drawing_cond)
	try
		while !(@atomic C.update_pending) && !isnothing(C.window)
			was_idle = true
			wait(C.drawing_cond)
		end
	finally
		unlock(C.drawing_cond)
	end
	return was_idle
end

# Blocks the calling task until time_ns() reaches t.
# Note: sleep and Timer rely on Julia's event loop, which may only run when the main thread yields. While the main thread is busy computing they would not return. We therefore let the thread itself sleep, in short steps such that other tasks and the garbage collector are not held up.
function wait_until(t::UInt64)
	while (now = time_ns()) < t
		if drawing_task_has_own_thread()
			Libc.systemsleep(min(1e-9(t - now), 0.001))
			yield()
		else
			sleep(max(1e-9(t - now), 0.001))
		end
	end
end

# Uploads the matrix to the GPU and redraws. May be called from any thread; it doesn't use GLFW functions that are restricted to the main thread.
function update_draw!(C::Canvas)
	lock(C.window_lock) # Prevents the window from being destroyed while drawing
	try
		isnothing(C.window) && return
		GLFW.MakeContextCurrent(C.window)
		C.diagnostic_level >= 1 && println("Canvas '$(C.name)': upload to GPU & redraw")
		glViewport(0, 0, @atomic(C.framebuffer_size)...) # In case the window was resized
		update!(C) 
		err = glGetError()
		if err != 0
			throw(ErrorException("GL Error code $err"))
		end
	finally
		isnothing(C.window) || detach_context() # Not allowed after GLFW has terminated
		unlock(C.window_lock)
	end
	return 
end

# Marks the canvas as changed and wakes the drawing task if needed.
# If an update was already pending, the drawing task has yet to clear the flag, and it only reads the pixels after that. The atomic swap guarantees that no change is missed.
# Returns whether this is the first request since the last draw.
@inline function request_update(C::Canvas)
	was_pending = @atomicswap C.update_pending = true
	was_pending || try_notify(C.drawing_cond)
	return !was_pending
end

@inline function mark_for_update(C::Canvas)
	isnothing(C.window) && return # The canvas was closed
	is_first = request_update(C)
	if drawing_task_has_own_thread()
		should_pause = is_first
	else
		# The drawing task only runs while we pause, so pausing only on the first write after a draw isn't enough: the next draw is likely not due yet at that point.
		t = time_ns()
		should_pause = t > C.next_update
		should_pause && (C.next_update = t + round(UInt64, 1e9/C.fps)) # Ensures that we won't yield again until at least 1/fps seconds have passed
		# Note that the drawing task will refine C.next_update once it is clear how long the update took. This is a mere minimal time between updates.
	end
	should_pause && sleep(0.001) # This ensures a 'long' yield to the polling task, and to the drawing task if it has no thread of its own
	return
end

@inline function try_notify(cond)
    lock(cond)
    try
        notify(cond)
	catch e 
		debug("Error during try_notify: $e")
    finally
        unlock(cond)
    end
end


#############
## Options ##
#############

_check_open(C::Canvas) = isnothing(C.window) && error("The canvas '$(C.name)' is closed.")

"""
	name!(C::Canvas, name::AbstractString)

Sets the window name of `C`.
"""
function name!(C::Canvas, name::AbstractString)
	_check_open(C)
	C.name = name
	GLFW.SetWindowTitle(C.window, C.name)
end

"""
	window_size!(C::Canvas, width::Integer, height::Integer)

Sets the window size to `width` × `height`.
"""
function window_size!(C::Canvas, width::Integer, height::Integer)
	_check_open(C)
	GLFW.SetWindowSize(C.window, width, height)
end

"""
	window_scale!(C::Canvas, scale::Real = 1)

Resizes the window size such that each element of the underlying matrix is displayed using `scale²` pixels on the screen. Calling `window_scale!(C)` thus makes each pixel correspond to a single matrix element.
"""
function window_scale!(C::Canvas, scale::Real = 1)
	width = round(Int, size(C.m)[2]*scale)
	height = round(Int, size(C.m)[1]*scale)
	window_size!(C, width, height)
end

"""
	diagnostic_level!(C::Canvas, level::Int)

Sets the diagnostic level. The diagnostic level determines the amount of information printed to the console.
"""
function diagnostic_level!(C::Canvas, level::Int)
	C.diagnostic_level = level
end

"""
	target_fps!(C::Canvas, fps::Real)

Sets the target frames per second.
"""
function target_fps!(C::Canvas, fps::Real)
	_check_fps(fps)
	C.fps = fps
end
_check_fps(fps) = fps > 0 || throw(ArgumentError("The target fps must be positive, but is $fps."))

"""
	show_fps!(C::Canvas, show::Bool=true)

Shows the frames per second in the window title of `C`.
"""
function show_fps!(C::Canvas, show::Bool=true)
	C.show_fps = show
end

# TODO: A function to rotate canvas (just changes quad vertices of course)


##################
## Colormapping ##
##################

"""
	map_to_rgb!(C::Canvas)

Recalculates the colors of all elements of `C`. Does not clear `C.changed`, nor does it upload the colors to the GPU. Use `request_update(C)` to let the drawing task do that.
"""
function map_to_rgb!(C::Canvas)
	first_error = _set_rgb!(C.rgb, C.m, C.colormap, axes(C.m, 1), axes(C.m, 2))
	_report_colormap_error(C, first_error)
end

"""
	map_changed_to_rgb!(C::Canvas)

Recalculates the colors of all elements of `C` that are marked as changed in `C.changed`, and clears these marks. Does not upload the colors to the GPU. Use `request_update(C)` to let the drawing task do that.
"""
function map_changed_to_rgb!(C::Canvas)
	while true
		colormap = C.colormap
		# The drawing task only knows functions that were defined before it started. invokelatest makes newer colormaps work too.
		Base.invokelatest(_map_changed_to_rgb!, C, colormap)
		C.colormap === colormap && return
		fill!(C.changed, true) # The colormap was replaced in the meantime, so some elements may have the wrong color
	end
end

# NOTE: The colormap is passed as an explicit argument such that the Julia compiler would specialize on it! This is very important for performance.
function _map_changed_to_rgb!(C::Canvas, colormap::F) where F <: Function
	first_error = nothing
	change_list = Vector{Int}(undef, size(C.m, 1)) # list of changed indices in the current column
	for j in axes(C.m, 2) # Iterate over columns, since the matrix is stored column-wise
		n = 0
		for first_row in 1:64:size(C.m, 1)
			block = first_row:min(first_row + 63, size(C.m, 1))
			reduce(|, @inbounds view(C.changed, block, j)) || continue # Skips unchanged blocks. This is much faster than checking the elements one by one.
			@inbounds for i in block
				if C.changed[i,j]
					C.changed[i,j] = false
					change_list[n += 1] = i
				end
			end
		end
		n == 0 && continue # No changed elements in this column
		Threads.atomic_fence() # The marks must be cleared before reading the elements. Otherwise, a simultaneous change could be missed.
		column_error = _set_rgb!(C.rgb, C.m, colormap, view(change_list, 1:n), j)
		isnothing(first_error) && (first_error = column_error)
	end
	_report_colormap_error(C, first_error)
end

# Reports an error as returned by _set_rgb!. Does nothing if supplied with nothing, i.e., if there were no errors.
_report_colormap_error(C::Canvas, ::Nothing) = nothing
function _report_colormap_error(C::Canvas, (i, j, e)::Tuple)
	@error("Error during colormapping for $(C.name), first one at element ($i,$j). Such elements keep their old color. Use `colormap!` to set a working colormap:\n$e")
end

# Recalculates the color of element (i,j). @inline makes this considerably faster for simple colormaps.
@inline function _set_rgb!(rgb, m, colormap::F, i::Integer, j::Integer) where F <: Function
	@inbounds begin
		color = UInt8.(colormap(m[i,j])) # should be a tuple of 3 elements
		rgb[1,i,j] = color[1]
		rgb[2,i,j] = color[2]
		rgb[3,i,j] = color[3]
	end
end

# Recalculates the colors of all elements in the given rows and columns. Elements for which the colormap fails keep their old color.
# Returns the first error as a tuple (i, j, error), or nothing if there were no errors.
function _set_rgb!(rgb, m, colormap::F, rows, cols) where F <: Function
	first_error = nothing
	for j in cols
		try # A try block for each element would be slow
			for i in rows
				_set_rgb!(rgb, m, colormap, i, j)
			end
		catch
			# Redo this column with a try block for each element, such that only the failing elements are skipped.
			for i in rows
				try
					_set_rgb!(rgb, m, colormap, i, j)
				catch e
					isnothing(first_error) && (first_error = (i, j, e))
				end
			end
		end
	end
	return first_error
end

"""
	colormap_grayscale(v)

Colormap from black (0) to white (1), or from 0 to 255 if `v` is an integer. Values outside of this range are truncated. This is the default for real numbers (except `Bool`) and for `UInt8`.
"""
function colormap_grayscale(v)
	v < 0 && (v = 0.0) # truncation
	v > 1 && (v = 1.0) # truncation
	r = round(UInt8, v*255)
	return (r,r,r)
end
function colormap_grayscale(v::Integer) 
	v < 0 && (v = 0) # truncation
	v > 255 && (v = 255) # truncation
	return UInt8.((v,v,v))
end

"""
	colormap_identity(v::NTuple{3, UInt8})

Colormap for elements that already are a tuple of red, green and blue values. This is the default for `NTuple{3, UInt8}`.
"""
colormap_identity(v::NTuple{3, UInt8}) = return v

"""
	colormap_rgb(v::Unsigned)

Colormap that interprets an unsigned integer as a color in the format `0xRRGGBB`, e.g., `0x00FF0000` is red for a `UInt32`. This is the default for unsigned integers, except for `UInt8`.
"""
function colormap_rgb(v::Unsigned)
	b = UInt8(v & 0xFF)
	g = UInt8((v >> 8) & 0xFF)
	r = UInt8((v >> 16) & 0xFF)
	return (r,g,b)
end

"""
	colormap_spy(v)

Colormap that shows zeros and `nothing` in black, and all other values in white. This is the default for elements that are not real numbers or colors, and for `Bool`.
"""
colormap_spy(v) = isnothing(v) ? UInt8.((0,0,0)) : UInt8.((255,255,255))
colormap_spy(v::Number) = iszero(v) ? UInt8.((0,0,0)) : UInt8.((255,255,255))

"""
	colormap_wheel(value::Real)

Colormap that goes around the color wheel for values from 0 to 1: blue, cyan, green, yellow, red, magenta, and back to blue. Values below 0 are black and those larger than or equal to 1 are white.
"""
function colormap_wheel(value::Real)
    if value < 0.0; r = g = b = 0.0;
    elseif value <= 1/6; r = 0.0; g = 6value; b = 1.0; 
    elseif value <= 2/6; r = 0.0; g = 1.0; b = 1.0 - 6value + 1; 
    elseif value <= 3/6; r = 6value - 2; g = 1.0; b = 0.0;
    elseif value <= 4/6; r = 1.0; g = 1.0 - 6value + 3; b = 0.0;
    elseif value <= 5/6; r = 1.0; g = 0.0; b = 6value - 4;
    elseif value <= 6/6; r = 1.0 - 6value + 5; g = 0.0; b = 1.0;
    else; r = g = b = 1.0; end
    round.(UInt8, 255 .*(r,g,b))
end

"""
	colormap_blue_to_red(value::Real)

Colormap from blue (0) to red (1), via cyan, green and yellow. Values outside of this range are truncated to blue or red.
"""
function colormap_blue_to_red(value::Real)
    if value < 0.0; r = g = 0.0; b = 1.0;
    elseif value <= 0.25; r = 0.0; g = 4 * value; b = 1.0; 
    elseif value <= 0.5; r = 0.0; g = 1.0; b = 1.0 - 4 * (value - 0.25); 
    elseif value <= 0.75; r = 4 * (value - 0.5); g = 1.0; b = 0.0;
    elseif value <= 1.0; r = 1.0; g = 1.0 - 4 * (value - 0.75); b = 0.0;
    else; r = 1.0; g = b = 0.0; end
    round.(UInt8, 255 .*(r,g,b))
end

# default colormaps during construction
default_colormap(::Type{<:Any}) = colormap_spy
default_colormap(::Type{<:Real}) = colormap_grayscale
default_colormap(::Type{Bool}) = colormap_spy # Bool is an Integer, so with colormap_grayscale true would be almost black
default_colormap(::Type{<:Unsigned}) = colormap_rgb
default_colormap(::Type{UInt8}) = colormap_grayscale
default_colormap(::Type{NTuple{3,UInt8}}) = colormap_identity


"""
	colormap!(C::Canvas{T}, colormap::Function)

Sets the color mapping function. `colormap` maps an element of type `T` to a `Tuple{UInt8, UInt8, UInt8}` representing RGB values. `colormap` may also return values that can be converted to `Tuple{UInt8, UInt8, UInt8}` using UInt8.(), e.g., `(255,0,0)`. You can define and pass your own colormap function, or use one of the predefined colormaps below. 
	
# Predefined colormaps
For real numbers:
- `colormap_grayscale`: From black (0) to white (1). For integers, from black (0) to white (255). Default for real numbers (except `Bool`) and `UInt8`.
- `colormap_blue_to_red`: From blue (0) to red (1), via cyan, green and yellow.
- `colormap_wheel`: Around the color wheel, starting (0) and ending (1) at blue.

For elements that are colors themselves:
- `colormap_rgb`: Unsigned integers in the format `0xRRGGBB`. Default for unsigned integers other than `UInt8`.
- `colormap_identity`: Default for `NTuple{3, UInt8}`.

For any type:
- `colormap_spy`: Black for zeros and `nothing`, white for all other values. Default for `Bool` and all types not covered by the colormaps above.

# Notes
If the colormap fails for some elements, e.g., because a value is larger than 255, an error is displayed and these elements keep their previous color.

The colormap is only called for elements that have changed. If its result also depends on something else, such as a global variable, call `colormap!` again to recolor all elements. Note that the colormap may be called from another thread.

# Examples
```julia
using SimpleCanvas
C = Canvas(rand(600, 800));
colormap!(C, colormap_blue_to_red) # predefined colormap

colormap!(C, v -> v < 0.5 ? (0,0,0) : (255,255,255)) # black and white

function black_to_red(v)
	v = clamp(v, 0, 1) # prevents errors for values outside of this range
	return (round(UInt8, 255v), 0, 0)
end
colormap!(C, black_to_red)
```
"""
function colormap!(C::Canvas, colormap::Function)
	C.colormap = colormap
	fill!(C.changed, true) # The drawing task will recalculate all colors
	mark_for_update(C)
end


###################################
## Matrix operations on a Canvas ##
###################################

size(C::Canvas)	= size(C.m)
getindex(C::Canvas, args...) = getindex(C.m, args...)

# Writes only mark which elements changed. The drawing task calculates their colors, see map_changed_to_rgb!.
# Note: C.changed is a Matrix{Bool} and not a BitMatrix, since elements of the latter share memory and can't be modified safely by multiple threads.

# Single element V
function setindex!(C::Canvas, V, I...)
    C.m[I...] = V # set matrix itself
	C.changed[I...] = true
	mark_for_update(C)
	return V # for seamless consistency with Base.setindex!
end

# Array V
function setindex!(C::Canvas, V::AbstractArray, I...)
    C.m[I...] = V # set matrix itself
	fill!(view(C.changed, I...), true)
	mark_for_update(C)
    return V # for seamless consistency with Base.setindex!
end


################################
## Updating GPU mirror matrix ##
################################

# Uploads texture tex to GPU at address textureP[1]
function to_gpu(tex::Array{UInt8,3}, textureP)
    size(tex)[1]!=3 && size(tex)[1]!=4 && (@error("texture format not supported"); return nothing)
    isrgba = size(tex)[1]==4
    width, height = size(tex)[2:3]

	glBindTexture(GL_TEXTURE_2D, textureP[1])
	glPixelStorei(GL_UNPACK_ALIGNMENT, 1) # The columns of tex follow each other without padding. By default, OpenGL assumes that each starts at a multiple of 4 bytes.
	if isrgba #rgba
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, tex)
	else #rgb
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, tex)
	end
	# glGenerateMipmap(GL_TEXTURE_2D)
	# glFinish() # supposedly blocks until GL upload finished
end

function to_gpu(C::Canvas)
	map_changed_to_rgb!(C)
	GLFW.MakeContextCurrent(C.window)
	textureP = [C.sprite.texture]
	to_gpu(C.rgb, textureP) 
end

# Requires that the OpenGL context is available on the calling thread
function update!(C::Canvas)
	isnothing(C.window) && return

	C.last_update = time_ns()
	@atomic C.update_pending = false # Must precede reading the pixels, see request_update

	to_gpu(C) # pushes data to be updated to the GPU
	redraw(C) # instructs the GPU to redraw
end

# does not push anything to gpu, just redraws. Is extremely fast (often <10μs)
# Requires that the OpenGL context is available on the calling thread
function redraw(C::Canvas)
	draw(C.sprite)
	GLFW.SwapBuffers(C.window)
end

end
