import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import norm

# Target distribution: p(x) = 1/3 N(-3, 1) + 2/3 N(3, 1)
def p_density(x):
    return (1/3) * norm.pdf(x, -3, 1) + (2/3) * norm.pdf(x, 3, 1)

# Variational distribution: q(x) = N(μ, σ²)
def q_density(x, mu, sigma):
    return norm.pdf(x, mu, sigma)

# Inclusive KL: KL(p||q)
def inclusive_kl(params):
    mu, sigma = params
    x = np.linspace(-10, 10, 10000)
    dx = x[1] - x[0]
    
    p_values = p_density(x)
    q_values = q_density(x, mu, sigma)
    q_values = np.maximum(q_values, 1e-10)  # Avoid log(0)
    
    integrand = p_values * np.log(p_values / q_values)
    kl = np.sum(integrand) * dx
    return kl

# Exclusive KL: KL(q||p)
def exclusive_kl(params):
    mu, sigma = params
    x = np.linspace(-10, 10, 10000)
    dx = x[1] - x[0]
    
    p_values = p_density(x)
    q_values = q_density(x, mu, sigma)
    p_values = np.maximum(p_values, 1e-10)  # Avoid log(0)
    
    integrand = q_values * np.log(q_values / p_values)
    kl = np.sum(integrand) * dx
    return kl

# Initial guess
initial_params = [0.0, 1.0]  # [μ, σ]

# Optimize for inclusive KL
inclusive_result = minimize(inclusive_kl, initial_params, method='L-BFGS-B', 
                           bounds=[(-10, 10), (0.1, 5.0)])
mu_inclusive, sigma_inclusive = inclusive_result.x

# Optimize for exclusive KL
exclusive_result = minimize(exclusive_kl, initial_params, method='L-BFGS-B',
                           bounds=[(-10, 10), (0.1, 5.0)])
mu_exclusive, sigma_exclusive = exclusive_result.x

print(f"Inclusive KL optimal parameters: μ = {mu_inclusive:.4f}, σ = {sigma_inclusive:.4f}")
print(f"Exclusive KL optimal parameters: μ = {mu_exclusive:.4f}, σ = {sigma_exclusive:.4f}")

# Calculate KL values
inclusive_kl_value = inclusive_kl([mu_inclusive, sigma_inclusive])
exclusive_kl_value = exclusive_kl([mu_exclusive, sigma_exclusive])

print(f"Inclusive KL value: {inclusive_kl_value:.6f}")
print(f"Exclusive KL value: {exclusive_kl_value:.6f}")

# Plot results
x = np.linspace(-10, 10, 1000)
plt.figure(figsize=(10, 6))

plt.plot(x, p_density(x), 'k', linewidth=2, label='Target: p(x) = 1/3 N(-3,1) + 2/3 N(3,1)')
plt.plot(x, q_density(x, mu_inclusive, sigma_inclusive), 'b--', linewidth=2,
         label=f'Inclusive KL: q(x) = N({mu_inclusive:.2f}, {sigma_inclusive:.2f}²)')
plt.plot(x, q_density(x, mu_exclusive, sigma_exclusive), 'r:', linewidth=2,
         label=f'Exclusive KL: q(x) = N({mu_exclusive:.2f}, {sigma_exclusive:.2f}²)')

plt.title('Comparison of Variational Approximations with Different KL Divergences', fontsize=14)
plt.xlabel('x', fontsize=12)
plt.ylabel('Probability Density', fontsize=12)
plt.legend(fontsize=10)
plt.grid(True)
plt.tight_layout()
plt.savefig('kl_comparison.png', dpi=300)
plt.show()

# Additional analysis - calculate the mean of the target distribution
x_dense = np.linspace(-10, 10, 10000)
p_dense = p_density(x_dense)
dx = x_dense[1] - x_dense[0]
mean_p = np.sum(x_dense * p_dense) * dx
mode_p = x_dense[np.argmax(p_dense)]

print(f"Mean of target distribution: {mean_p:.4f}")
print(f"Mode of target distribution: {mode_p:.4f}")