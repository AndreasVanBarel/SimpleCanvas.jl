# Adding a name here makes it part of the public interface. Removing or changing one is a breaking change.
public_names = [
	:SimpleCanvas, :Canvas,
	:colormap!, :name!, :window_size!, :window_scale!,
	:target_fps!, :show_fps!, :actual_fps,
	:colormap_grayscale, :colormap_wheel, :colormap_blue_to_red,
	:colormap_rgb, :colormap_identity, :colormap_spy,
]

@testset "Exported names" begin
	@test Set(names(SimpleCanvas)) == Set(public_names)
end

@testset "Documentation of $name" for name in public_names
	@test haskey(Base.Docs.meta(SimpleCanvas), Base.Docs.Binding(SimpleCanvas, name))
end

@testset "Included colormaps" begin
	black, white, red, green, blue = (0,0,0), (255,255,255), (255,0,0), (0,255,0), (0,0,255)
	@test colormap_grayscale.((-1.0, 0.0, 1.0, 2.0)) == (black, black, white, white)
	@test colormap_grayscale.((-1, 0, 100, 255, 256)) == (black, black, (100,100,100), white, white)
	@test colormap_blue_to_red.((-1.0, 0.0, 0.5, 1.0, 2.0)) == (blue, blue, green, red, red)
	@test colormap_wheel.((-1.0, 0.0, 1/3, 2/3, 1.0, 2.0)) == (black, blue, green, red, blue, white)
	@test colormap_rgb(0x00FF0000) == red
	@test colormap_identity((0x01, 0x02, 0x03)) == (1,2,3)
	@test colormap_spy.((0, 0.0, nothing, 3, "text")) == (black, black, black, white, white)
end

@testset "Options" begin
	C = Canvas(rand(150, 200); width=400, height=300)
	name!(C, SubString("A name", 3))
	@test C.name == "name"
	window_size!(C, Int32(500), Int32(350))
	@test wait_for(() -> (@atomic C.framebuffer_size) == (500, 350))
	for fps in (0, -1, NaN)
		@test_throws ArgumentError target_fps!(C, fps)
	end

	close(C)
	@test_throws ErrorException name!(C, "name")
	@test_throws ErrorException window_size!(C, 400, 300)
	@test_throws ErrorException window_scale!(C, 2)
end
