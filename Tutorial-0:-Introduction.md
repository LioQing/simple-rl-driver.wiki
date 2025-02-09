# Introduction

Welcome to the tutorial of creating a simple reinforcement learning (RL) driver using [Python](https://www.python.org/) and [NumPy](https://numpy.org/). Since we are not going to use any high-level machine learning frameworks, such as [TensorFlow](https://www.tensorflow.org/), you will be able to understand the fundamentals of reinforcement learning and deep neural networks in general.

# Project Scaffold

Although we will be doing most of the programming by ourselves to get the most out of the tutorial, there will be some existing code that are trivial and annoying to implement already implemented for you.

> [!NOTE]
>
> The implemented code in the scaffold are as follows:
>
> - [`track`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/train)
> - Part of [`game.main`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/game/main.py)
> - Part of [`train.main`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/train/main.py)
> - [`engine.entity.ai_colored_gene_car`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/entity/ai_colored_gene_car.py)
> - [`engine.entity.track`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/entity/track.py)
> - [`engine.activations`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/activations.py)
> - [`engine.bezier_curve`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/bezier_curve.py)
> - [`engine.car_nn_vis.py`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/car_nn_vis.py)

## Tutorial 0 Branch

The scaffold is in the [workshop-tutorial-0](https://github.com/LioQing/simple-rl-driver/tree/workshop-tutorial-0) branch of this repo, so let's start by cloning it.

```bash
# Clone the repository
git clone https://github.com/LioQing/simple-rl-driver.git

# Checkout the workshop-tutorial-0 branch
git checkout workshop-tutorial-0
```

Next we want to install all the dependencies using [Pip](https://pypi.org/project/pip/).

```bash
python -m pip install -r requirements.txt
```

The dependencies are as follows:

- [NumPy](https://numpy.org): For numerical operations and linear algebra.
- [Pygame](https://www.pygame.org): For game development.
- [Shapely](https://shapely.readthedocs.io): For geometric operations, specifically ray casting and collision detection.

Next, we are going to take a look at the implemented code in the branch.

## Track Editor Mode

First of all, a complete track editor as already been implemented, which will let us draw any custom track with ease. It is implemented in the [`track`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/train) module.

Try it with.

```bash
python main.py track -t my_track
```

> [!NOTE]
>
> If `my_track` already exists, it will open the track and allow you to continue editing it.
>
> All tracks are stored in [data/tracks](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/data/tracks).

The controls are as follows:

| Key | Action |
| :---: | :---: |
| Press left mouse button | Add a point |
| Hold and drag left mouse button | Edit the curve |
| Press right mouse button | Remove a point |
| Press `Ctrl` + `S` | Save the track |
| Press `Ctrl` + `Z`, `Del`, `Backspace`, `Esc` | Undo |
| Press `Ctrl + H` | Flip the track horizontally |
| Press `Ctrl + V` | Flip the track vertically |
| Press `Ctrl` + `Q` | Quit the program |

## Utility Functions

First we will look at [`engine.utils`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/utils.py) which contains some useful functions.

- [`rot_mat`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/utils.py#L8): Given the radian, returns a 2D [rotation matrix](https://en.wikipedia.org/wiki/Rotation_matrix), so multiplying a 2D vector with this will rotate the vector.
- [`vec`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/utils.py#L24): Given the x and y coordinates, returns a 2D [vector](https://en.wikipedia.org/wiki/Euclidean_vector), it is returned in [`numpy.ndarray`](https://numpy.org/doc/2.1/reference/generated/numpy.ndarray.html) of shape `(,2)` representing a column vector so that it can be easily used with NumPy functions.
- [`dir`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/utils.py#L38): Given the radian, returns a 2D [unit vector](https://en.wikipedia.org/wiki/Unit_vector) representing the direction.
- [`clamp`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/utils.py#L51): Given any value, the minimum and maximum allowed values, returns the clamped value.

## Track Entity

Since the track editor is implemented, the track entity is also implemented in [`engine.entity.track`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/entity/track.py).

Here are some of the most important things about it we should know, because we are going to use them in the coming tutorials:

- [`Track.polyline`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/entity/track.py#L27): List of vectors forming the line segments of the track, which can be used to track car's progress.
- [`Track.shapely_linear_ring`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/entity/track.py#L32): List of vectors forming the border of the track, which can be used to check if cars are within the track.
- [`Track.get_start_dir`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/entity/track.py#L67): Returns unit vector representing which direction should cars be facing when the race starts.
- [`Track.load`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/entity/track.py#L81): Loads the track given the name.
- [`Track.draw`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/entity/track.py#L110): Draws the track given the screen and the camera, we will implement the camera in the next tutorial.

## Activation Functions

In the [`engine.activations`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/entity/activations.py) module are [activation functions](https://en.wikipedia.org/wiki/Activation_function) for the neural network. For now, not understanding them is fine, just know that they are used in neural network to keep the output values from each layer within a certain range while preserving the continuity of the function.

## Gameplay and Training Mode

Part of [`game.main`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/game/main.py) and [`train.main`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/train/main.py) have been implemented.

The current implementation allows the program to consume command line arguments and pass them to the `main_scene` functions as `args: argparse.Namespace`, we will use it in future tutorials to allow users to pass in arguments.

Both modes also contains a `load_nn` function for loading saved neural network, and the training mode contains a `save_nn` function for saving neural networks.

## Other Implemented Modules

Other implemented modules in the scaffold is not very important, here is a short description of what each of them do.

- [`engine.entity.ai_colored_gene_car`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/entity/ai_colored_gene_car.py): A variant of the AI car class that we will implement in [tutorial 2](https://github.com/LioQing/simple-rl-driver/wiki/Tutorial-3:-AI-Car), but will have extra features to display its parameters/weights as colors, see [extra features tutorial](https://github.com/LioQing/simple-rl-driver/wiki/Extra-Features-Tutorial) for a more detailed description.
- [`engine.bezier_curve`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/bezier_curve.py): Bezier curve modeul used by the track editor for editing track curves.
- [`engine.car_nn_vis`](https://github.com/LioQing/simple-rl-driver/blob/workshop-tutorial-0/engine/car_nn_vis.py): Car neural network visualization module used for displaying a real time view of the neural network including the parameters/weights and the activation values.