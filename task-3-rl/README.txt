LIDAR LAB | Task 3
Open Navigate.html directly. Run starts the policy. Switch to Before training to try the same start with goal steering alone. Use the map editing dropdown then click the arena. Reset retains edits. Next map replaces them. The simulation runs locally without an Arduino.

Python 3.10+ with NumPy (python -m pip install numpy). From this directory:
python evaluate.py
python train.py
python evaluate.py
The first command reproduces scores.csv and builds Navigate.html from template.html and the weights. Training replaces weights.npy. Reevaluate and refresh the page after training. On this PC, use Run.cmd to evaluate or Run.cmd train to retrain and evaluate.

world.py implements batched dynamics and analytic ray intersections. The robot is a 12 cm radius disk with 15 cm track, ideal passive caster, 0.5 m/s wheel limit, 100 ms sample interval, 60% motor response per step. Collision checked at step endpoints. LiDAR is ideal, centered, full circle, 36 beams, 3 m cap, no noise. Goal bearing and range assume accurate localization. Real LiDAR alone does not give these. Match sensor placement, field of view, timing and robot dimensions before transfer. No hardware interface.

train.py uses clipped PPO with a linear Gaussian actor on 15 features and a quadratic critic. Initial throttle depends on goal cosine, steering on goal sine. PPO learns changes to both, including how to use scan sectors and left-right asymmetry. No obstacle coordinates or path enter the actor. Reward = 25 times distance reduction in metres minus time, steering and proximity costs, plus 12 on arrival or minus 14 on impact. Goal within 22 cm, timeout 26 s. Seed 11, 96 robots, 160 updates of 48 steps. Four random circles, one near the direct route.

evaluate.py tests deterministic actions on 100 scenarios per obstacle count at seed 9281. Times include successes only. The browser includes all 100 four-obstacle test maps. Custom edits are outside these scores. Layouts are open rooms with left-to-right trips. No memory, maze solving, shortest-path guarantee or real-world validation. Some congested layouts can overlap or block passage. One training seed. No safety guarantee. If changing physics or features, update the matching browser equations in template.html too.

VERSION 2 | Hardware-independent experiments
Open Navigate.html. Press Compare all to run the same layout with each controller. Try Slalom or Dead end. Choose Draw wall and click both endpoints. Walls are overlapping circular samples. Clear obstacles removes all geometry. Noise settings add deterministic per-step range errors and clip to 0–3 m. Reset repeats the same sequence.

A* receives the complete map. It searches an eight-connected 7.5 cm grid to the 22 cm goal region with 15.5 cm obstacle clearance for the robot centre. A steering controller follows that route. The grid distance is an approximate reference, not an exact physical optimum. No grid route can also mean insufficient clearance or resolution. PPO never sees this route. The two methods have different information available.

The browser implements the new experiments. Python still trains the original obstacle policy. Run node benchmark.cjs from this folder with Node 20 to regenerate benchmark.csv after building Navigate.html. The benchmark runs the browser logic headlessly for 100 maps per setting. Noise uses one repeatable sequence, not a calibrated sensor distribution. Do not interpret small differences as evidence of improvement.
