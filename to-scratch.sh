#!/bin/bash --login
# Exit on any error
set -e

# Clean up
echo "Removing scratch directory ..."
rm -rf ~/scratch/comp34111-hex-gaming || true

echo "Copying updated code to scratch directory ..."
cp -r ../comp34111-hex-gaming ~/scratch/

cd ~/scratch/comp34111-hex-gaming

echo "Final clean up to prepare scratch directory ..."
rm -rf .git/ doc/
rm README.md
