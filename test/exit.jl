# Exits while a canvas is still open. Called by runtests.jl, which checks whether Julia exits normally.

using SimpleCanvas
SimpleCanvas.GLFW.WindowHint(SimpleCanvas.GLFW.VISIBLE, false)

function write_for(C, seconds)
	stop = time() + seconds
	k = 0
	while time() < stop
		k += 1
		C[1 + k%600, 1 + k%800] = 0.5
	end
end

C = Canvas{Float64}(600, 800)
situation = ARGS[1]
if situation == "idle"
	sleep(0.3)
elseif situation == "drawing" # The last changes are still being drawn
	write_for(C, 0.5)
elseif situation == "writing" # Another thread is still writing
	Threads.@spawn write_for(C, 20)
	sleep(0.5)
else
	error("Unknown situation: $situation")
end
exit()
