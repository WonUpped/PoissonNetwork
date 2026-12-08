# Note to the Professor:
# please do not try and break any of the CLI inputs, they were made for the project demo and I promise you will break it

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0)
pi = torch.pi

#---------------Equations----------------------------------
# Helper unctions to pull the x and y coordinates from the input tensor
x = lambda xy: xy[:, 0:1]
y = lambda xy: xy[:, 1:2]

# Each problem is defined by a manufactured exact solution u(x, y) and
# the source term f = laplacian(u) that produces it
PROBLEMS = {
    "1": {
        "name": "u = sin(pi x) sin(pi y)",
        "exact":  lambda xy: torch.sin(pi * x(xy)) * torch.sin(pi * y(xy)),
        "source": lambda xy: -2 * pi**2 * torch.sin(pi * x(xy)) * torch.sin(pi * y(xy)),
    },
    "2": {
        "name": "u = sin(2 pi x) sin(3 pi y)",
        "exact":  lambda xy: torch.sin(2 * pi * x(xy)) * torch.sin(3 * pi * y(xy)),
        "source": lambda xy: -13 * pi**2 * torch.sin(2 * pi * x(xy)) * torch.sin(3 * pi * y(xy)),
    },
    "3": {
        "name": "u = exp(x) sin(pi y)  (non-zero boundary)",
        "exact":  lambda xy: torch.exp(x(xy)) * torch.sin(pi * y(xy)),
        "source": lambda xy: (1 - pi**2) * torch.exp(x(xy)) * torch.sin(pi * y(xy)),
    },
}


# --- Menu ------------------------------------------------------------------
# lets the user pick the problem and training set when the script runs
print("=== 2D Poisson Neural Network ===\n")
for key, p in PROBLEMS.items():
    print(f"  {key}) {p['name']}")

# Choose a proper option otherwise you will break the code
choice = input("\nChoose an equation (1-3): ").strip()
# pull out the chosen problems exact solution and source term
exact = PROBLEMS[choice]["exact"]
source = PROBLEMS[choice]["source"]

# aditional inputs for some hyperparameters
epochs = input("Number of epochs: ")                                    # training iterations
n_collocation = input("Number of interior (collocation) points: ")      # random points inside the square per iteration
n_boundary = input("Number of boundary points per edge: ")              # random points on each of the 4 edges per iteration
lam = input("Weight on the boundary loss: ")                            # weight on the boundary loss

# default hyperparameters if the user does not enter any values
if epochs == "":
    epochs = int(5000)
else:
    epochs = int(epochs)

if n_collocation == "":
    n_collocation = int(1000)
else:
    n_collocation = int(n_collocation)

if n_boundary == "":
    n_boundary = int(250)
else:
    n_boundary = int(n_boundary)

if lam == "":
    lam = float(10.0)
else:
    lam = float(lam)

#---------------Network------------------------------------
# This is the the network, with 2 inputs, 2 hidden layers with 32 nuerons each, and 1 output
# Tanh is the activation  function
net = nn.Sequential(
    nn.Linear(2, 32), nn.Tanh(), # Changed from 1 input to two, to allow for a 2D approach
    nn.Linear(32, 32), nn.Tanh(), 
    nn.Linear(32, 1),
)

# Adam optimizer with learning rate of 1e-3
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
 
# --- Training --------------------------------------------------------------
for epoch in range(epochs+1):
    # Now generates random coordinates inside the domain where each row contains an (x, y) coordinate
    xy = torch.rand(n_collocation, 2, requires_grad=True)
    u = net(xy)

    #First derivatives; du/dx and du/dy
    grads = torch.autograd.grad(
        u, xy,
        torch.ones_like(u),
        create_graph=True
    )[0]

    # column 0 holds the derivative with respect to x, column 1 with respect to y
    du_dx = grads[:, 0:1]
    du_dy = grads[:, 1:2]

    # second derivatives: d2u/dx2 and d2u/dy2
    d2u_dx2 = torch.autograd.grad(
        du_dx, xy, torch.ones_like(du_dx), 
        create_graph=True)[0][:, 0:1]
    d2u_dy2 = torch.autograd.grad(
        du_dy, xy, torch.ones_like(du_dy), 
        create_graph=True)[0][:, 1:2]

    # PDE residual: Laplacian(u) - f
    residual = d2u_dx2 + d2u_dy2 - source(xy.detach())
    # how badly the PDE is viloated
    loss_pde = (residual ** 2).mean()
 
    # random points along all four edges
    t = torch.rand(n_boundary, 1)
    zeros, ones = torch.zeros_like(t), torch.ones_like(t)
    xb = torch.cat([
        torch.cat([zeros, t], dim=1),  # x = 0
        torch.cat([ones, t], dim=1),   # x = 1
        torch.cat([t, zeros], dim=1),  # y = 0
        torch.cat([t, ones], dim=1),   # y = 1
    ], dim=0)
 
    # Boundary values come from the exact solution
    loss_bc = ((net(xb) - exact(xb)) ** 2).mean()

    # boundary values come from the exact solution
    # penalizes the network for differeing from the required boundary values
    loss = loss_pde + lam * loss_bc

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # prints progress every 500 epochs
    if epoch % 500 == 0:
        print(f"epoch {epoch:5d} | loss {loss.item():.3e} | "
              f"pde {loss_pde.item():.3e} | bc {loss_bc.item():.3e}")
 
# --- Evaluation ------------------------------------------------------------
# build a regular 200 x 200 grid of test points covering the unit square
n_test = 200 #num of tests
axis = torch.linspace(0, 1, n_test)
X, Y = torch.meshgrid(axis, axis, indexing="ij")
xy_test = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)

with torch.no_grad():
    # reshape back into a 2D grid so it cna be plotted on a contour map
    u_pred = net(xy_test).reshape(n_test, n_test)
    u_true = exact(xy_test).reshape(n_test, n_test)

# relative L2 error: size of the error divided by size of the true solution
# lower is better
rel_l2 = torch.linalg.vector_norm(u_pred - u_true) / torch.linalg.vector_norm(u_true)
print(f"\nRelative L2 error: {rel_l2.item():.3e}")

#------Visualizations------------------------
# three side by sude panels
fig, ax = plt.subplots(1, 3, figsize=(15, 4))

# (data, title) pairs for each panel
panels = [(u_true, "Exact solution"),
          (u_pred, "PINN prediction"),
          ((u_pred - u_true).abs(), "Absolute error")]
    


for axis_plot, (values, title) in zip(ax, panels):
    # filled contour plot of the calues over the (x, y) grid using 30 color levels
    contour = axis_plot.contourf(
        X.numpy(),
        Y.numpy(),
        values.detach().numpy(),    # convert the tensor to a NumPy for matplotlib
        levels=30
        
    )

    axis_plot.set_title(title)
    axis_plot.set_xlabel("x")
    axis_plot.set_ylabel("y")
    # Colorbar for each panel
    fig.colorbar(contour, ax=axis_plot)
# overall title showing the accuracy score
fig.suptitle(f"Relative L2 error: {rel_l2.item():.3e}", fontsize=14)
plt.tight_layout()
plt.show()

# ----------------Query loop--------------------------------------------
# runs another CLI after the plot window is closed to query values from the graph
print("\n --- Network Query (type q to quit) ---")
while True:
    loop = input("\n would you like to query the network? (y/n): ").strip().lower()
    if loop != "y":
        break

    x_query = input("\n enter x coordinate (0-1): ").strip()
    if x_query.lower() == "q":
        break
    y_query = input("\n enter y coordinate (0-1): ").strip()
    if y_query.lower() == "q":
        break
    x_query, y_query = float(x_query), float(y_query)

    point = torch.tensor([[x_query, y_query]])
    with torch.no_grad():
        u_pred = net(point).item()
        u_true = exact(point).item()

    print(f"    At ({x_query}, {y_query}):")
    print(f"        Network prediction: {u_pred:.6f}")
    print(f"        Exact solution: {u_true:.6f}")
    print(f"        Absolute error: {abs(u_pred - u_true):.6f}")