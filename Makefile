# ====== COMMANDS ======
# srun --partition=gpu --gres=gpu:1 --cpus-per-task=2 --mem=16G --time=1:00:00 --pty bash 交互式gpu写法

run_gpu:
	sbatch run_rfdiffusion.sh
	
clean:
	rm -rf scripts/examples/example_outputs/*.pdb
	rm -rf scripts/examples/example_outputs/*.trb
	rm -rf scripts/examples/example_outputs/*/)