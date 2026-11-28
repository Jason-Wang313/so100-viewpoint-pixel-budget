# SO100 camera views under a fixed pixel budget

When the gripper obscures a cube, is an extra view more useful than a higher-resolution front view? This MuJoCo experiment compares a 340×240 front view with a 240×170 front view plus a 240×170 side view. Both settings process 81,600 pixels per observation and their aspect ratios differ by less than 1%. Both see the same cube displacements and gripper approach heights and use the same grasp controller.

A red-object detector localizes the visible portion of the cube. Each centroid is projected onto the known tabletop cube-center plane, and available estimates are averaged. The simulated cube state is used to score localization and lift success. Report detection rate alongside conditional error because a blocked camera can produce no estimate. Different gripper approach heights are a proxy for occlusion severity; the output includes pixel counts per view to help check this assumption.

## Run

Use the publicly available [ETH Zurich Robot Learning course scene](https://github.com/mees-robot-learning-course/ethz-course-2026) from revision `2e089e97d84968182c1ffa2e1bc8177530feb6fe`. Clone it separately so its mesh paths resolve. A working MuJoCo offscreen rendering backend is required.

```sh
python -m pip install -r requirements.txt
git clone https://github.com/mees-robot-learning-course/ethz-course-2026.git
git -C ethz-course-2026 checkout 2e089e97d84968182c1ffa2e1bc8177530feb6fe
python experiment.py ethz-course-2026/hw3_imitation_learning/so101_gym/assets/so100_transfer_cube_obstacle_ee.xml
```

This is a single-object, calibrated-camera experiment using a known cube height and simple color segmentation. The data and code are for simulation.

**Status:** Implemented. No experiment results are included.
