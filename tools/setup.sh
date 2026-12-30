#!/usr/bin/env bash
# What pip does not install, at the versions behind the published results:
#   third_party/mujoco_menagerie   the Unitree G1 (BSD-3-Clause)
#   third_party/mujoco_warp        MuJoCo Warp as NablaPO patches it, the simulator of the evaluation
# Run it in the activated Python environment, from the repository's directory. It can be repeated.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
menagerie=third_party/mujoco_menagerie
if [[ ! -d $menagerie/.git ]]; then
  git clone -q --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git $menagerie
  git -C $menagerie sparse-checkout set unitree_g1
fi
git -C $menagerie -c advice.detachedHead=false checkout -q f3b6013629c7b94f8ee93fd977b161fa8350f9bc
nablapo-setup-warp "$PWD/third_party/mujoco_warp"
echo "setup OK"
