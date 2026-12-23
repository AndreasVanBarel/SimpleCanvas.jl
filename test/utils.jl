# Functions used by the tests

using Logging

const SC = SimpleCanvas
const GLFW = SC.GLFW
const GL = SC.ModernGL

GLFW.WindowHint(GLFW.VISIBLE, false) # Hides the windows created from now on


## Waiting

# Waits until condition() holds. Returns whether this happened in time.
wait_for(condition; timeout=10) = timedwait(condition, timeout; pollint=0.002) == :ok

# Waits until all changes to C are drawn
function wait_for_draw(C)
	drawn = wait_for(() -> !(@atomic C.update_pending))
	lock(() -> nothing, C.window_lock) # The drawing task holds this lock until it has finished drawing
	return drawn
end

is_closed(C) = isnothing(C.window) && istaskdone(C.drawing_task) && istaskdone(C.polling_task)


## Colors

# The colors that C should have, calculated element by element
function expected_rgb(C, colormap=C.colormap)
	rgb = zeros(UInt8, 3, size(C)...)
	for I in CartesianIndices(C.m)
		rgb[:, I] .= UInt8.(colormap(C.m[I]))
	end
	return rgb
end

function has_correct_colors(C, colormap=C.colormap)
	return wait_for_draw(C) && C.rgb == expected_rgb(C, colormap) && !any(C.changed)
end


## Reading back what is displayed

# Calls f() while the OpenGL context of C is available to the calling thread
function with_context(f, C)
	lock(C.window_lock) do
		GLFW.MakeContextCurrent(C.window)
		try
			GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
			return f()
		finally
			SC.detach_context()
		end
	end
end

# The colors stored on the GPU, in the same format as C.rgb
function read_texture(C)
	with_context(C) do
		texture = zeros(UInt8, size(C.rgb))
		GL.glBindTexture(GL.GL_TEXTURE_2D, C.sprite.texture)
		GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, texture)
		return texture
	end
end

# The colors in the window, in the same format as C.rgb. Reads the pixel at the center of each element.
function read_window(C)
	with_context(C) do
		width, height = @atomic C.framebuffer_size
		pixels = zeros(UInt8, 3, width, height)
		GL.glViewport(0, 0, width, height)
		SC.draw(C.sprite)
		GL.glReadPixels(0, 0, width, height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, pixels)
		rows, cols = size(C)
		x(j) = floor(Int, (j - 0.5)*width/cols) + 1
		y(i) = height - floor(Int, (i - 0.5)*height/rows) # OpenGL starts at the bottom
		return [pixels[c, x(j), y(i)] for c in 1:3, i in 1:rows, j in 1:cols]
	end
end


## Errors

# Collects logged errors, such that tests can check them. Other messages are ignored.
struct ErrorLog <: AbstractLogger
	messages::Vector{String}
	lock::ReentrantLock
end
Logging.min_enabled_level(::ErrorLog) = Logging.Error
Logging.shouldlog(::ErrorLog, args...) = true
Logging.handle_message(log::ErrorLog, level, message, args...; kwargs...) = lock(() -> push!(log.messages, string(message)), log.lock)

const error_log = ErrorLog(String[], ReentrantLock())

# Returns the errors logged since the previous call
take_errors!() = lock(() -> splice!(error_log.messages, 1:length(error_log.messages)), error_log.lock)

# Runs f() while all errors are collected in error_log, including those of the tasks of a canvas
function with_error_log(f)
	previous = global_logger(error_log)
	try
		f()
	finally
		global_logger(previous)
	end
end
