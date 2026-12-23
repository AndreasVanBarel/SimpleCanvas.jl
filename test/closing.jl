@testset "close" begin
	C = Canvas(rand(60, 80))
	@test repr(C) == "Canvas{Float64} named 'Simple Canvas'"
	close(C)
	@test isnothing(C.window)
	@test wait_for(() -> is_closed(C))
	@test repr(C) == "Canvas{Float64} named 'Simple Canvas' (closed)"

	# A closed canvas can still be used as a matrix, and closed again
	C[1,1] = 0.5
	@test C[1,1] == 0.5
	close(C)
	@test isnothing(C.window)
end

@testset "Closing the window" begin
	C = Canvas(rand(60, 80))
	GLFW.SetWindowShouldClose(C.window, true) # This is what clicking the X does
	@test wait_for(() -> is_closed(C))
end

function write_until_closed(C)
	stop = time() + 10
	k = 0
	while !isnothing(C.window) && time() < stop
		k += 1
		C[1 + k%60, 1 + k%80] = rand()
	end
end

@testset "Closing while drawing" begin
	canvases = Canvas[]
	for k in 1:30
		C = Canvas(rand(60, 80))
		push!(canvases, C)
		task = Threads.@spawn write_until_closed(C)
		sleep(0.01 + rand()/50)
		if k%3 == 0
			close(C)
		elseif k%3 == 1
			GLFW.SetWindowShouldClose(C.window, true)
		else
			wait(Threads.@spawn close(C)) # possibly from another thread
		end
		wait(task)
	end
	@test wait_for(() -> all(is_closed, canvases))
end

@testset "No canvases left open" begin
	@test wait_for(() -> isempty(SC.open_canvases))
end
