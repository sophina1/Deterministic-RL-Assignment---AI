# ---------------- Deterministic RL Assignment ----------------
import random
import pandas as pd
# -------------- Environment Setup --------------
states = {(0, 0), (1, 0), (2, 0), (0, 1),
          (1, 1), (2, 1), (0, 2), (1, 2),
          (2, 2), (0, 3), (1, 3), (2, 3)}
terminal_states = {(1,1), (2,1), (1,2), (2,3)}
rewards = {(1,1): -10, (2,1): -20, (1,2): 10,
           (2,3): 20, (0,0): 0, (1,0): 0, 
           (2,0): 0, (0,1): 0, (0,2): 0, 
           (0,3): 0, (1,3): 0, (2,2): 0}
actions = ['U', 'D', 'L', 'R']
gammas = [0.1, 0.5, 0.9] # Discount factors (𝛾)
Max_Iterations = 100 # Max loop iterations

# -------------- Deterministic State Transition --------------
def apply(s, a):
    if s in terminal_states: 
        return s
    x, y = s
    if a == 'L': 
        x = max(0, x-1)
    if a == 'R':
        x = min(2, x+1)
    if a == 'U':
        y = min(3, y+1)
    if a == 'D':
        y = max(0, y-1)
    return (x, y)

# -------------- Task 1: Value Iteration --------------
def value_iteration(gamma):
    V = {}
    for s in states: 
        V[s] = 0 # Initialize value function
    for k in range(1, Max_Iterations + 1):
        change = False
        for s in states:
            if s in terminal_states:
                continue # V[s] = rewards[s]
            for a in actions:
                s1 = apply(s, a)
                v = V[s]
                # Bellman update: V(s) = max_a [R(s1) + 𝛾 * V(s1)]
                V[s] = max(V[s], rewards[s1] + gamma * V[s1])
                if v != V[s]: 
                    change = True
        if not change: 
            break
    
    policy = {} 
    for s in states: 
        policy[s] = None
    for s in states:
        if s in terminal_states: 
            continue
        best_v, best_action = float('-inf'), None
        for a in actions:
            s1 = apply(s, a)
            v = rewards[s1] + gamma * V[s1]
            if v > best_v: 
                best_v = v
                best_action = a
        policy[s] = best_action # Optimal action for state s
    
    return V, policy, k

# -------------- Task 2: Policy Iteration --------------
def policy_iteration(gamma):
    policy = {} # Initialize random policy for non-terminal states
    for s in states:
        if s in terminal_states: 
            continue
        policy[s] = random.choice(actions)
    tolerance = 1e-4
    for k in range(1, Max_Iterations + 1):
        V = {}
        for s in states: 
            V[s] = 0
        # Policy Evaluation
        while True: 
            delta = 0
            for s in states: 
                if s in terminal_states: 
                    continue 
                s1 = apply(s, policy[s])
                new_v = rewards[s1] + gamma * V[s1]
                delta = max(delta, abs(V[s] - new_v))
                V[s] = new_v
            if delta < tolerance:
                break

        # Policy Improvement
        stable = True
        for s in states:
            if s in terminal_states: 
                continue
            best_v, best_a = float('-inf'), None
            for a in actions:
                s1 = apply(s, a)
                val = rewards[s1] + gamma * V[s1]
                if val > best_v:
                    best_v = val
                    best_a = a
            if best_a != policy[s]:
                policy[s] = best_a
                stable = False
        if stable: 
            break

    return V, policy, k

# -------------- Task 3: Q-Learning --------------

def q_learning(gamma):
    Q = {} # Initialize Q-table
    for s in states: 
        Q[s] = [0] * len(actions)

    for k in range(1, Max_Iterations + 1):
        change = False
        for s in states:
            if s in terminal_states: continue
            for i, a in enumerate(actions):
                s1 = apply(s, a)
                max_q = max(Q[s1])
                q = rewards[s1] + gamma * max_q
                if q != Q[s][i]:
                    Q[s][i] = q
                    change = True
        if not change: break

    policy = {}
    for s in states:
        if s in terminal_states: continue
        best_index = Q[s].index(max(Q[s]))
        policy[s] = actions[best_index]

    return Q, policy, k

# -------------- Results --------------
results = []
for gamma in gammas:
    V_vi, policy_vi, iter_vi = value_iteration(gamma)
    V_pi, policy_pi, iter_pi = policy_iteration(gamma)
    Q_q, policy_q, iter_q = q_learning(gamma)

    results.append({
        "Algorithm": "Value Iteration",
        "𝛾": gamma,
        "Iterations": iter_vi,
        "Policy": [policy_vi.get(s) for s in sorted(states) if s not in terminal_states],
        "V2": V_vi.get((0,1), 0),
        "V3": V_vi.get((0,2), 0),
        "Notes": "Long-term planning" if gamma > 0.5 else ("Moderate-term" if gamma > 0.1 else "Short-term")
    })

    results.append({
        "Algorithm": "Policy Iteration",
        "𝛾": gamma,
        "Iterations": iter_pi,
        "Policy": [policy_pi.get(s) for s in sorted(states) if s not in terminal_states],
        "V2": V_pi.get((0,1), 0),
        "V3": V_pi.get((0,2), 0),
        "Notes": "Long-term planning" if gamma > 0.5 else ("Moderate-term" if gamma > 0.1 else "Short-term")
    })

    results.append({
        "Algorithm": "Q-Learning",
        "𝛾": gamma,
        "Iterations": iter_q,
        "Policy": [policy_q.get(s) for s in sorted(states) if s not in terminal_states],
        "V2": max(Q_q.get((0,1), [0])),  # Use max Q-value for that state
        "V3": max(Q_q.get((0,2), [0])),
        "Notes": "Long-term planning" if gamma > 0.5 else ("Moderate-term" if gamma > 0.1 else "Short-term")
    })

# -------------- Display Comparative Table --------------
df = pd.DataFrame(results)
print("\n================ Comparative Analysis ================")
print(df)

# -------------- Conclusion --------------
# Policy Iteration converges the fastest among the three algorithms.
# As the 𝛾 value increases, the magnitude of the value function increases as well.
# The 𝛾 value directly influences how much the agent considers future rewards.
# When 𝛾 is low, the agent's focus is almost exclusively on the immediate rewards
# and tends to ignore future consequences. When y is moderate, the preference between
# short-term and long-term outcomes is for the most part balanced. When 𝛾 is high, the 
# agent prioritizes long-term rewards, even if that requires making moves that provide 
# no immediate benefit.
# A low 𝛾 value (0.1) produces policies that aim to reach rewards in the fastest and most 
# direct manner.A moderate 𝛾 value (0.5) produces similar policies to that of 0.1 but starts
# to account more for the overall structure of the environemnt. # A high 𝛾 value (0.9) produces
# policies that are more strategic, sophisticated and future oriented, choosing paths that may 
# initially seem indirect but end up maximizing the long-term gain.
