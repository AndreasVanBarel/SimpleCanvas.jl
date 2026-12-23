using LinearAlgebra

@testset "Drawing without further writes" begin
	C = Canvas{Float64}(300, 400)
	for _ in 1:10
		sleep(0.02)
		C[2,2] = rand()
		C[1,1] = rand()
		@test wait_for(() -> !(@atomic C.update_pending); timeout=1)
	end
	close(C)
end

if SC.drawing_task_has_own_thread()
	@testset "Drawing while the main thread is busy" begin
		C = Canvas{Float64}(300, 400)
		for _ in 1:10
			sleep(0.02)
			C[2,2] = rand()
			C[1,1] = rand()
			stop = time() + 1
			while (@atomic C.update_pending) && time() < stop
				GC.safepoint() # Computes without letting other tasks run
			end
			@test !(@atomic C.update_pending)
		end
		close(C)
	end
end

@testset "In place QR factorization" begin
	A = randn(300, 400)
	C = Canvas(A)
	first_draw = C.last_update
	F = qr!(C)
	@test C.last_update > first_draw # The canvas was drawn in the meantime
	@test Matrix(F.Q)*F.R ≈ A
	@test has_correct_colors(C)
	@test read_texture(C) == C.rgb
	close(C)
end

@testset "Target fps" begin
	C = Canvas{Float64}(60, 80; width=320, height=240, fps=30)
	stop = time() + 2
	k = 0
	while time() < stop
		k += 1
		C[1 + k%60, 1 + k%80] = 0.5
	end
	@test 5 <= actual_fps(C) <= 35
	target_fps!(C, 60)
	@test C.fps == 60
	close(C)
end

@testset "Resizing" begin
	C = Canvas(rand(150, 200); width=400, height=300)
	window_size!(C, 600, 450)
	@test wait_for(() -> (@atomic C.framebuffer_size) == (600, 450))
	@test wait_for_draw(C)
	@test read_window(C) == C.rgb
	window_scale!(C, 2)
	@test wait_for(() -> (@atomic C.framebuffer_size) == (400, 300))
	close(C)
end
