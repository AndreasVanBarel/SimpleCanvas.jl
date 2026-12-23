M = rand(200, 300)

@testset "From a matrix" begin
	C = Canvas(M)
	@test C isa Canvas{Float64}
	@test C == M
	@test (@atomic C.framebuffer_size) == (300, 200) # width, height
	C[1,1] = 5.0
	@test M[1,1] != 5.0 # C contains a copy
	close(C)

	for A in (M', view(M, 1:120, 1:130))
		C = Canvas(A)
		@test C == A
		close(C)
	end
end

@testset "With element type" begin
	C = Canvas{Float32}(M)
	@test C isa Canvas{Float32}
	@test C == Float32.(M)
	close(C)

	C = Canvas{Float64}([1 2; 3 4])
	@test C isa Canvas{Float64}
	@test C == [1 2; 3 4]
	close(C)
end

@testset "With rows and columns" begin
	C = Canvas{Float64}(200, 300)
	@test C isa Canvas{Float64}
	@test size(C) == (200, 300)
	@test all(iszero, C)
	close(C)
end

@testset "Keyword arguments" begin
	colormap(v) = (0x01, 0x02, 0x03)
	C = Canvas(M; width=400, height=350, name="Test", colormap, fps=30, show_fps=false)
	@test (@atomic C.framebuffer_size) == (400, 350)
	@test C.name == "Test"
	@test C.colormap === colormap
	@test C.rgb[:, 7, 8] == [1, 2, 3]
	@test C.fps == 30
	@test !C.show_fps
	close(C)
end

@testset "Invalid arguments" begin
	@test_throws MethodError Canvas(rand(3))
	@test_throws MethodError Canvas(M, 300, 200)
	@test_throws MethodError Canvas(M; unknown=1)
	@test_throws ArgumentError Canvas(M; fps=0)
end

@testset "Copying" begin
	C = Canvas(M)
	@test copy(C) isa Matrix{Float64}
	@test copy(C) == C
	C2 = Canvas(C) # A second canvas with its own window
	@test C2 == C
	@test C2.window != C.window
	close(C2)
	@test_throws ErrorException deepcopy(C)
	@test_throws ErrorException deepcopy([C])
	close(C)
end

@testset "Finalizer" begin
	for C in (Canvas(M), Canvas{Float32}(M), Canvas{Float64}(3, 3))
		finalize(C)
		@test isnothing(C.window)
	end
end
