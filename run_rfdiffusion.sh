#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -o logs/rf_%j.out

# ====== ENV ======
cd RFantibody
mkdir -p ../logs
module load gcc/15.2.0-fasrc01
source .venv/bin/activate

# ====== CONFIG ======
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

TARGET="scripts/examples/example_inputs/rsv_site3.pdb"
FRAMEWORK="scripts/examples/example_inputs/hu-4D5-8_Fv.pdb"
OUT_PREFIX="scripts/examples/example_outputs/${TIMESTAMP}/ab_des"
NUM=1
LOOPS="H1:7,H2:6,H3:5-13,L1:8-13,L2:7,L3:9-11"
HOTSPOTS="T305,T456"

mkdir -p scripts/examples/example_outputs/${TIMESTAMP}

# ====== RUN ======
echo "Starting RFdiffusion..."

rfdiffusion \
-t $TARGET \
-f $FRAMEWORK \
-o $OUT_PREFIX \
-n $NUM \
-l "$LOOPS" \
-h "$HOTSPOTS"

echo "Finished!"