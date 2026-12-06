import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0)

#---------------Network------------------------------------
# This is the the network, with 1 input, 2 hidden layers with 32 nuerons each, and 1 output
# Tanh is the activation  function
net = nn.Sequential(
    nn.Linear(1, 32), nn.Tanh(),
    nn.Linear(32, 32), nn.Tanh(), 
    nn.Linear(32, 1),
)
 
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
pi = torch.pi
lam = 10.0  # weight on the boundary loss
 
# Boundary points
xb = torch.tensor([[0.0], [1.0]])
 
# --- Training --------------------------------------------------------------
for epoch in range(5001):
    # Fresh random collocation points inside (0, 1) each iteration
    x = torch.rand(200, 1, requires_grad=True)
    u = net(x)
 
    # First and second derivatives via automatic differentiation
    du = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    d2u = torch.autograd.grad(du, x, torch.ones_like(du), create_graph=True)[0]
 
    residual = d2u + pi**2 * torch.sin(pi * x)  # u'' - f, where f = -pi^2 sin(pi x)
 
    loss_pde = (residual**2).mean()
    loss_bc = (net(xb) ** 2).mean()
    loss = loss_pde + lam * loss_bc
 
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Prints the loss every 500 epochs
    if epoch % 500 == 0:
        print(f"epoch {epoch:5d} | loss {loss.item():.3e} | "
              f"pde {loss_pde.item():.3e} | bc {loss_bc.item():.3e}")
 
# --- Evaluation ------------------------------------------------------------
xt = torch.linspace(0, 1, 200).reshape(-1, 1)
with torch.no_grad():
    u_pred = net(xt)
u_exact = torch.sin(pi * xt)
 
rel_l2 = torch.norm(u_pred - u_exact) / torch.norm(u_exact)
print(f"\nRelative L2 error: {rel_l2.item():.3e}")
 
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(xt, u_exact, label="exact sin(pi x)")
ax[0].plot(xt, u_pred, "--", label="PINN")
ax[0].set_xlabel("x"); ax[0].set_ylabel("u"); ax[0].legend()
ax[1].plot(xt, (u_pred - u_exact).abs())
ax[1].set_xlabel("x"); ax[1].set_title("Absolute error")
plt.tight_layout()
plt.show()