@testset "Writing" begin
	C = Canvas(rand(60, 80); width=320, height=240)
	@test has_correct_colors(C)

	# Single elements
	C[3,4] = 0.9
	C[77] = 0.1
	C[CartesianIndex(5,6)] = 0.4
	@test has_correct_colors(C)

	# Multiple elements
	C[:,3] = rand(60)
	C[7,:] = rand(80)
	C[2:9, 5:8] = rand(8, 4)
	C[[1,5], [2,9]] = rand(2, 2)
	@test has_correct_colors(C)
	C[:] = rand(4800)
	@test has_correct_colors(C)
	C[C .> 0.5] = zeros(count(C .> 0.5))
	@test has_correct_colors(C)

	# Broadcasting and conversion
	C[1:3,:] .= 0.7
	C .= C .* 0.5
	@test has_correct_colors(C)
	fill!(C, 0.25)
	C[4, 1:10] = 1:10
	@test has_correct_colors(C)
	close(C)
end

@testset "Element types" begin
	C = Canvas{UInt32}(50, 70; width=350, height=250)
	C[2,3] = 0x00010203
	@test has_correct_colors(C, colormap_rgb)
	close(C)

	C = Canvas(fill((0x01, 0x02, 0x03), 50, 70); width=350, height=250)
	C[1,2] = (0x09, 0x08, 0x07)
	@test has_correct_colors(C, colormap_identity)
	close(C)

	C = Canvas([true false; false true]; width=400, height=300)
	@test C.rgb[:, 1, 1] == [255, 255, 255]
	@test C.rgb[:, 1, 2] == [0, 0, 0]
	close(C)
end

@testset "Changing the colormap" begin
	C = Canvas(rand(60, 80); width=320, height=240)
	for colormap in (colormap_wheel, colormap_blue_to_red, colormap_grayscale)
		colormap!(C, colormap)
		@test has_correct_colors(C, colormap)
	end

	# The drawing task started before this function was defined
	@eval new_colormap(v) = (round(UInt8, 100v), 0x01, 0x02)
	Base.invokelatest() do
		colormap!(C, new_colormap)
		@test has_correct_colors(C, new_colormap)
	end
	close(C)
end

@testset "map_to_rgb!" begin
	C = Canvas(rand(60, 80); width=320, height=240)
	wait_for_draw(C)
	C.m .= rand(60, 80) # Bypasses the canvas, so the changes are not noticed
	@test C.rgb != expected_rgb(C)
	SC.map_to_rgb!(C)
	@test C.rgb == expected_rgb(C)
	close(C)
end

@testset "Failing colormap" begin
	take_errors!()
	M = rand(60, 80)
	M[3,4] = M[5,4] = NaN # The default colormap fails for NaN
	C = Canvas(M; width=320, height=240)
	errors = take_errors!()
	@test length(errors) == 1 # Only the first failing element is reported
	@test occursin("(3,4)", errors[1])

	# All other elements have the correct color
	C.m[3,4] = C.m[5,4] = 0.0
	@test C.rgb == expected_rgb(C)

	C[2,2] = 0.5
	wait_for_draw(C)
	color = C.rgb[:, 2, 2]
	C[2,2] = NaN
	C[30,40] = 0.77
	wait_for_draw(C)
	@test length(take_errors!()) == 1
	@test C.rgb[:, 2, 2] == color # keeps its old color
	@test C.rgb[:, 30, 40] == fill(round(UInt8, 0.77*255), 3)

	C[2,2] = 0.1
	@test has_correct_colors(C)
	@test isempty(take_errors!())
	close(C)
end

@testset "Changing the colormap during a draw" begin
	started = Threads.Atomic{Bool}(false)
	released = Threads.Atomic{Bool}(false)
	function blocking_colormap(v) # Blocks the drawing task in the middle of calculating the colors
		started[] = true
		while !released[]
			sleep(0.001)
		end
		return (0x01, 0x02, 0x03)
	end

	C = Canvas(rand(60, 80); width=320, height=240)
	colormap!(C, blocking_colormap)
	@test wait_for(() -> started[])
	colormap!(C, colormap_grayscale)
	released[] = true
	@test has_correct_colors(C, colormap_grayscale)
	close(C)
end

# Writes for the given number of seconds
function write_values(C, seconds, k)
	stop = time() + seconds
	while time() < stop
		k += 1
		C[1 + 7k%60, 1 + 11k%80] = (k%1000)/1000
	end
end

@testset "Simultaneous writes and colormap changes" begin
	C = Canvas(rand(60, 80); width=320, height=240)
	colormaps = (colormap_grayscale, colormap_wheel, colormap_blue_to_red)
	incorrect = 0
	for k in 1:40
		colormap!(C, colormaps[1 + k%3])
		task = Threads.@spawn write_values(C, 0.02, k)
		write_values(C, 0.02 + rand()/50, 2k)
		wait(task)
		colormap = colormaps[1 + (k+1)%3]
		colormap!(C, colormap)
		has_correct_colors(C, colormap) || (incorrect += 1)
	end
	@test incorrect == 0
	close(C)
end
