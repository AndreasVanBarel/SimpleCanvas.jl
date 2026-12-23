# Heights that are not a multiple of 4 used to cause wrong pixels and crashes, because of the way OpenGL reads the data.
small_sizes = [(rows, cols) for rows in 1:9 for cols in (2, 7, 8)]
large_sizes = [(10, 8), (33, 33), (101, 120), (97, 64), (98, 64), (99, 64), (100, 64), (599, 801), (600, 800)]

@testset "$rows×$cols" for (rows, cols) in [small_sizes; large_sizes]
	scale = max(1, cld(300, cols)) # Windows does not allow very narrow windows
	colormap(v) = (round(UInt8, 255v), round(UInt8, 255 - 255v), 0x07)
	C = Canvas(rand(rows, cols); width=scale*cols, height=min(scale*rows, 600), colormap)
	C[:,:] = rand(rows, cols)
	@test has_correct_colors(C)
	@test read_texture(C) == C.rgb
	@test read_window(C) == C.rgb

	# Changing one element should change exactly one element in the window
	C[:,:] .= 1.0
	wait_for_draw(C)
	before = read_window(C)
	C[rows, cols] = 0.5
	wait_for_draw(C)
	changed = findall(vec(any(read_window(C) .!= before; dims=1)))
	@test changed == [rows*cols]
	close(C)
end
