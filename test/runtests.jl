# Runs all tests, both with multiple threads and with a single thread, since drawing works differently in these cases.
# Each combination runs in its own Julia process. To run the tests in the current session instead, include all_tests.jl.
# The windows are hidden, but a display and OpenGL 3.3 are required.

using Test

# Whether the given script finishes successfully within the given number of seconds
function run_julia(script, args...; threads, timeout)
	load_path = join(LOAD_PATH, Sys.iswindows() ? ';' : ':')
	cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) --threads=$threads $(joinpath(@__DIR__, script)) $args`
	process = run(pipeline(ignorestatus(addenv(cmd, "JULIA_LOAD_PATH" => load_path)); stdout=stdout, stderr=stderr); wait=false)
	if timedwait(() -> process_exited(process), timeout) == :timed_out
		println("$script $(join(args, ' ')) did not finish within $timeout seconds")
		kill(process)
		return false
	end
	return success(process)
end

multiple_threads = "4,1"
single_thread = VERSION >= v"1.12" ? "1,0" : "1" # Older versions have no interactive thread by default, and do not accept 0

@testset "SimpleCanvas" begin
	@testset "Threads: $threads" for threads in (multiple_threads, single_thread)
		@test run_julia("all_tests.jl"; threads, timeout=300)
	end

	# Julia should exit normally, even if a canvas is still in use
	@testset "Exit while $situation" for (situation, repetitions) in ("idle" => 1, "drawing" => 1, "writing" => 6)
		# Without close_all, Julia only crashes in about half of the cases while writing. Hence the repetitions.
		@test all(asyncmap(_ -> run_julia("exit.jl", situation; threads=multiple_threads, timeout=60), 1:repetitions; ntasks=3))
	end
end
