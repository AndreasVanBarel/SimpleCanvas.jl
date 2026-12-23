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
