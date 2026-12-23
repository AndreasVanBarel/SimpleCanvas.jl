# Runs all tests in the current Julia process.

using Test
using SimpleCanvas

include("utils.jl")

@testset "Threads: $(Threads.nthreads(:default)) default, $(Threads.nthreads(:interactive)) interactive" begin
	with_error_log() do
		@testset "Interface" begin include("interface.jl") end
		@testset "Constructors" begin include("constructors.jl") end
		@testset "Colors" begin include("colors.jl") end
		@testset "Sizes" begin include("sizes.jl") end
		@testset "Drawing" begin include("drawing.jl") end
		@testset "Closing" begin include("closing.jl") end
		@test isempty(take_errors!()) # The tasks of a canvas report errors by logging them
	end
end
