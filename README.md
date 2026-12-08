# PoissonNetwork
A Neural Network Solution of The Poisson Equation

## Features
* 1D neural network model to solve the poisson equation
* 2D neural network model to solve the poisson equation
    - 2D model allows custom variables and value queries

## Usage
```bash
python Poisson1D.py
```
```bash
python Poisson2D.py
```

## Queries
To get to the CLI query you must close the graph pop up at the end of the program. Press 'q' and hit enter anytime to exit the program when in the query interface.

Example of the CLI when running the program:
```bash
=== 2D Poisson Neural Network ===

  1) u = sin(pi x) sin(pi y)
  2) u = sin(2 pi x) sin(3 pi y)
  3) u = exp(x) sin(pi y)  (non-zero boundary)

Choose an equation (1-3): 1
Number of epochs: 5000
Number of interior (collocation) points: 1000
Number of boundary points per edge: 250
Weight on the boundary loss: 100
epoch     0 | loss 1.073e+02 | pde 1.061e+02 | bc 1.280e-02
epoch   500 | loss 1.244e+00 | pde 5.363e-01 | bc 7.082e-03
epoch  1000 | loss 7.023e-01 | pde 3.378e-01 | bc 3.646e-03
epoch  1500 | loss 2.825e-01 | pde 1.464e-01 | bc 1.361e-03
epoch  2000 | loss 1.152e-01 | pde 7.799e-02 | bc 3.717e-04
epoch  2500 | loss 5.206e-02 | pde 3.685e-02 | bc 1.520e-04
epoch  3000 | loss 3.053e-02 | pde 2.542e-02 | bc 5.109e-05
epoch  3500 | loss 1.241e-02 | pde 1.111e-02 | bc 1.296e-05
epoch  4000 | loss 8.899e-03 | pde 8.078e-03 | bc 8.214e-06
epoch  4500 | loss 5.901e-03 | pde 5.463e-03 | bc 4.373e-06
epoch  5000 | loss 3.390e-03 | pde 3.166e-03 | bc 2.239e-06

Relative L2 error: 1.763e-03

 --- Network Query (type q to quit) ---

 would you like to query the network? (y/n): y

 enter x coordinate (0-1): 0.557 

 enter y coordinate (0-1): 0.775
    At (0.557, 0.775):
        Network prediction: 0.639874
        Exact solution: 0.639063
        Absolute error: 0.000811

 would you like to query the network? (y/n): y

 enter x coordinate (0-1): q
```