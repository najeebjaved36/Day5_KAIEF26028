import random

# --- Q-LEARNING AGENT ---
class QLearner:
    def __init__(self, alpha=0.5, epsilon=0.1, gamma=0.9):
        self.Q = {}             # Q[state][action] = expected value
        self.alpha = alpha      # Learning rate
        self.epsilon = epsilon  # Exploration probability
        self.gamma = gamma      # Discount factor

    def get_q(self, state, action):
        return self.Q.get((state, action), 0.0)

    def choose_action(self, state, actions):
        # Epsilon-Greedy strategy
        if random.random() < self.epsilon:
            return random.choice(actions)
        
        # Best action select karein (q-value ke hisaab se)
        best_action = max(actions, key=lambda a: self.get_q(state, a))
        return best_action

    def update(self, state, action, reward, next_state, next_actions):
        # Bellman Equation update
        best_next = max((self.get_q(next_state, a) for a in next_actions), default=0.0)
        old_q = self.get_q(state, action)
        new_q = old_q + self.alpha * (reward + self.gamma * best_next - old_q)
        self.Q[(state, action)] = new_q

# --- MAZE ENVIRONMENT ---
class MazeEnv:
    def __init__(self):
        # 3x3 Grid
        # S = Start (0,0), G = Goal (2,2), W = Wall (1,1)
        # S . .
        # . W .
        # . . G
        self.rows = 3
        self.cols = 3
        self.start = (0, 0)
        self.goal = (2, 2)
        self.wall = (1, 1)
        self.state = self.start
        
        self.all_actions = ['UP', 'DOWN', 'LEFT', 'RIGHT']

    def reset(self):
        self.state = self.start
        return self.state

    def actions(self, state):
        return self.all_actions

    def step(self, state, action):
        r, c = state
        
        # Move calculate karein
        if action == 'UP': r -= 1
        elif action == 'DOWN': r += 1
        elif action == 'LEFT': c -= 1
        elif action == 'RIGHT': c += 1
        
        next_state = (r, c)
        
        # Grid boundaries aur wall check karein
        if r < 0 or r >= self.rows or c < 0 or c >= self.cols or next_state == self.wall:
            next_state = state  # Invalid move, wahin rahega
            reward = -5         # Boundary/Wall hit karne ki penalty
            done = False
        elif next_state == self.goal:
            reward = 100        # Goal par pohanchne ka reward
            done = True
        else:
            reward = -1         # Har step par choti penalty (shortest path dhoondhne ke liye)
            done = False
            
        self.state = next_state
        return next_state, reward, done

# --- TRAINING LOOP ---
def train_agent():
    env = MazeEnv()
    agent = QLearner(alpha=0.5, epsilon=0.2, gamma=0.9)
    episodes = 500
    
    print("Agent ki training shuru ho rahi hai...")
    for episode in range(episodes):
        state = env.reset()
        done = False
        
        while not done:
            possible_actions = env.actions(state)
            action = agent.choose_action(state, possible_actions)
            next_state, reward, done = env.step(state, action)
            
            next_actions = env.actions(next_state) if not done else []
            agent.update(state, action, reward, next_state, next_actions)
            
            state = next_state
            
    print(f"Training mukammal ho gayi! {episodes} episodes complete.")
    return agent, env

# --- TEST THE TRAINED AGENT ---
def test_agent(agent, env):
    print("\n--- Testing Trained Agent (Optimal Path) ---")
    state = env.reset()
    agent.epsilon = 0.0  # Exploration off kar dein (ab sirf best knowledge use karega)
    done = False
    path = [state]
    
    while not done:
        action = agent.choose_action(state, env.actions(state))
        state, _, done = env.step(state, action)
        path.append(state)
        
        # Infinite loop se bachne ke liye safe check
        if len(path) > 20: 
            print("Agent rasta bhatak gaya!")
            break
            
    print(f"Agent ne yeh rasta liya: {path}")
    print(f"Kiya agent goal {env.goal} tak pohncha? {'Haan' if state == env.goal else 'Nahi'}")

# Script Run Karna
if __name__ == "__main__":
    trained_agent, environment = train_agent()
    test_agent(trained_agent, environment)