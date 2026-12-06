import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0)

#---------------Network------------------------------------
# This is the the network, with 2 inputs, 2 hidden layers with 32 nuerons each, and 1 output
# Tanh is the activation  function
net = nn.Sequential(
    nn.Linear(2, 32), nn.Tanh(), # Changed from 1 input to two, to allow for a 2D approach
    nn.Linear(32, 32), nn.Tanh(), 
    nn.Linear(32, 1),
)
 
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
pi = torch.pi
lam = 10.0  # weight on the boundary loss


#hyperparameters
epochs = 5000
n_collocation = 1000
n_boundary = 250

 
# --- Training --------------------------------------------------------------
for epoch in range(epochs+1):
    # Now generates random coordinates inside the domain where each row contains an (x, y) coordinate
    xy = torch.rand(n_collocation, 2, requires_grad=True)
    u = net(xy)

    #First derivatives; du/dx and du/dy
    grads = torch.autograd.grad(
        u, xy,
        grad_outputs=torch.ones_like(u),
        create_graph=True
    )[0]

    du_dx = grads[:, 0:1]
    du_dy = grads[:, 1:2]

    # Second derivatives: d2u/dx2 and d2u/dy2
    grads_x = torch.autograd.grad(
        du_dx, xy,
        grad_outputs=torch.ones_like(du_dx),
        create_graph=True
    )[0]

    grads_y = torch.autograd.grad(
        du_dy, xy,
        grad_outputs=torch.ones_like(du_dy),
        create_graph=True
    )[0]

    d2u_dx2 = grads_x[:, 0:1]
    d2u_dy2 = grads_y[:, 1:2]

    # Laplacian
    laplacian = d2u_dx2 + d2u_dy2

    # Poisson equation residual
    residual = (
        laplacian
        + 2 * pi**2
        * torch.sin(pi * xy[:, 0:1])
        * torch.sin(pi * xy[:, 1:2])
    )

    loss_pde = (residual ** 2).mean() ##loss pde calculated here now, after residual is calculated
 

    #--------Boundary Conditions------
    
    # Random points along all four edges
    t = torch.rand(n_boundary, 1)

    zeros = torch.zeros_like(t)
    ones = torch.ones_like(t)

    xb = torch.cat([
        torch.cat([zeros, t], dim=1),  # x = 0
        torch.cat([ones, t], dim=1),   # x = 1
        torch.cat([t, zeros], dim=1),  # y = 0
        torch.cat([t, ones], dim=1),   # y = 1
    ], dim=0)

    loss_bc = (net(xb) ** 2).mean() ##boundary loss calculated

    #Total Loss calculated here
    loss = loss_pde + lam * loss_bc

    #update network parameters
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Prints the loss every 500 epochs
    if epoch % 500 == 0:
        print(f"epoch {epoch:5d} | loss {loss.item():.3e} | "
              f"pde {loss_pde.item():.3e} | bc {loss_bc.item():.3e}")
 
# --- Evaluation ------------------------------------------------------------
n_test = 200 #num of tests
axis = torch.linspace(0, 1, n_test)
X, Y = torch.meshgrid(axis, axis, indexing="ij")
xy_test = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)

with torch.no_grad():
    u_pred = net(xy_test).reshape(n_test, n_test)
u_exact = torch.sin(pi * X) * torch.sin(pi * Y)
 
rel_l2 = (torch.linalg.vector_norm(u_pred - u_exact)/torch.linalg.vector_norm(u_exact))
print(f"\nRelative L2 error: {rel_l2.item():.3e}")

#------Visualizations------------------------
 
fig, ax = plt.subplots(1, 3, figsize=(15, 4))

plots = [
    (u_exact, "Exact solution"),
    (u_pred, "PINN prediction"),
    ((u_pred - u_exact).abs(), "Absolute error")
    
]

for axis_plot, (values, title) in zip(ax, plots):
    contour = axis_plot.contourf(
        X.numpy(),
        Y.numpy(),
        values.detach().numpy(),
        levels=30
        
    )

    axis_plot.set_title(title)
    axis_plot.set_xlabel("x")
    axis_plot.set_ylabel("y")
    fig.colorbar(contour, ax=axis_plot)

plt.tight_layout()
plt.show()
