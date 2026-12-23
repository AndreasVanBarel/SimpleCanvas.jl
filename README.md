# SimpleCanvas.jl
A simple canvas for drawing to the screen pixel by pixel. A `Matrix` is wrapped in the custom type `Canvas` that subtypes `AbstractMatrix`. 
One can read and write from that canvas as if it were any other `Matrix`, but the contents are shown in real time on the screen. 
This happens partially asynchronously for efficiency reasons.
One could pass the canvas to any function that takes an `AbstractMatrix` parameter, and see in real time how that function updates the matrix. 
This could be educational for understanding certain linear algebra algorithms, e.g., in place `qr!` or `lu!`.

<img width="500" height="539" alt="A QR factorization shown in real time on a canvas" src="https://github.com/user-attachments/assets/f9ee36f2-4003-41a9-9020-b5314bd3c881" />

*A QR factorization of an 800×800 matrix, shown in real time. See the [code](#qr-factorization) below.*

SimpleCanvas was developed and tested on Windows. The test suite also passes on Linux, using a virtual display and software rendering. macOS is not officially supported yet.

## Installation

By using the [package manager](https://pkgdocs.julialang.org/v1/getting-started/):

```julia
] add SimpleCanvas
```

Requires Julia 1.10 or later, and a graphics driver that supports OpenGL 3.3.

# Examples

### Random rectangles

```julia
using SimpleCanvas

m = zeros(600,800);
c = Canvas(m); # c can be used as if it were a matrix

# draw random rectangles
for i = 1:10000
    i%100 == 0 && println("drawing $i")
    x,y = rand(1:600-50), rand(1:800-50)
    c[x:x+50, y:y+50] .= 1 .- c[x:x+50, y:y+50]
end

# close(c) # or manually close the window
```

### QR factorization

This is the code for the animation at the top. Since `c` is an `AbstractMatrix`, it can be passed directly to `qr!`, which then overwrites it column by column.

```julia
using SimpleCanvas, LinearAlgebra

# black for 0, orange for positive and blue for negative values
function orange_blue(v)
	x = min(abs(v)/1.5, 1)
	t = v > 0 ? (x, x/2, 0) : (0, x/2, x)
	return round.(UInt8, t.*255)
end

n = 800
A = [sin(2pi*i*j/(16n)) + 0.1randn() for i=1:n, j=1:n]
c = Canvas(A; colormap=orange_blue)
qr!(c)
```

# Features 

### Creating a canvas

```julia
Canvas(m)                 # shows a copy of the matrix m
Canvas{Float64}(600, 800) # 600 rows and 800 columns, filled with zeros
Canvas(m; width=1600, height=1200, name="My canvas") # with a given window size and name
```

The keyword arguments `colormap`, `fps` and `show_fps` are also available. See `?Canvas` for details.

### Custom color map

Change the color map by calling `colormap!(c, cmap)`. The function `cmap` should map a value in `c` (whatever type it may have) to a `Tuple{UInt8, UInt8, UInt8}` representing the red, green and blue channels. You can use your own colormap or predefined ones, see `?colormap!` for details.

E.g.,

```julia
w, h = 800, 600
start, stop = -0.2, 1.2
c = Canvas(ones(h).*LinRange(start, stop, w)') # h×w Canvas{Float64}
colormap!(c, colormap_blue_to_red) # predefined colormap

# custom colormap
function black_to_red(v)
	v = clamp(v, 0, 1) # prevents errors for values outside of this range
	return (round(UInt8, 255v), 0, 0)
end
colormap!(c, black_to_red)
```

### Other options

Given a `Canvas c`:
 - `name!(c,n)` changes the window name to `n`.
 - `window_size!(c,w,h)` sets the window size to `w` by `h`.
 - `window_scale!(c,scale=1)` sets the window size to the size of the underlying canvas, scaled by `scale`.
 - `target_fps!(c,t)` sets target fps to `t`.
 - `show_fps!(c,true)` shows fps measurement in window title.

# Notes

- For the best performance, use at least two threads, e.g., by starting Julia with `julia -t 2`. The canvas is then drawn in parallel with your code. With a single thread, writing to the canvas is slower, and the canvas is not updated while your code computes without writing to it. Julia 1.12 and later use two threads by default, older versions only one.
- Do not edit the fields of a `Canvas` directly. E.g., use `colormap!` instead of editing `c.colormap`.
- Support for multiple simultaneous canvases is experimental.


