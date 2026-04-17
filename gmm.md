# Revisit: Backward of dot
if a · b = L and:
![](g.png)
and consider the dot operation,
![](dlda.png)
so dLoss/da = g * b, vice versa

# Revisit: backward of MatMul

```
Given dC/dL[i, j] we want to know
dA = ∂L / ∂A    
dB = ∂L / ∂B    

```

```
C = A @ B 

Observe for a certain i:
C[i, j] 
= A[i, :] (dot) B[:, j] **FOR ALL J**
=> grad_A[i, :] = grad_C[i, j] * B[:, j] **FOR ALL J**
```

*if f(x) and g(x) both contributes to L(f(x), g(x)), what will be dL/dx?
![](sum_over_path.png)


So we sum the contributions of all paths:
```
=> grad_A[i, :] = sum over j (grad_C[i, j] * grad_B[:, j])
```
grad_A = einsum 'mn, kn -> mk', grad_C @ B
grad_B = einsun 'mn, kn -> mk', grad_C @ A


# GMM
1. 输入
```
1. 前向
[]