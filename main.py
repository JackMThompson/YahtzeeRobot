#Yhatzee ML project - Main file
#Jack Thompson
#02/09/2025

#---IMPORTS---
from cProfile import label
import YahtzeeEnvironment
import YahtzeeAgent as YA
import gymnasium as gym

import os
import numpy as np
import time
import progressbar
import matplotlib.pyplot as plt

#---PARAMETER ADJUSTMENTS------
steps = 3000               #number of games the agent will play (each consisting of 13 rounds)
gamma = 0.99                #gamma (discount factor)
actor_l_rate = 5e-3         #initial learning rate
actor_decay_steps = 1000    #actor learning rate decay steps
actor_decay_rate = 0.995     #actor learning rate decay rate
critic_l_rate =1e-3         #set learning rate 
entropy_coef = 0.01         #entropy coefficent to subtract from the actor loss 
grad_clip_lim = 0.5         #maximum gradient permitted using gradient clipping

reward_buffer_size = 65                  #window for use in rolling average (5 games worth)
reward_buffer = [0] * reward_buffer_size #store multiple games worth of previous rewards


#---ENVIRONMENT------
np.random.seed(0)

env = gym.make("gymnasium_env/Yahtzee-v0")
#reset environment to start a new episode
observation, info = env.reset()
print(f"Starting observation: {observation}")

#---AGENT-----
bot = YA.Agent(gamma, 
               actor_l_rate, 
               critic_l_rate, 
               entropy_coef, 
               grad_clip_lim, 
               actor_decay_steps, 
               actor_decay_rate)

#---DATA RECORDING----
all_rewards = []                    #spot to store all rewards used for training
mean_rewards = []                   #spot to store mean rewards
results = np.zeros(steps)           #spot to store game performance during training
critic_loss = np.zeros(steps)       #spot to store critic loss during training

#setup progressbar
time.sleep(2)
os.system("cls")
print("------------Starting Training-----------")
b = progressbar.ProgressBar(maxval=steps)
b.start()

for s in range(steps):
    #reset game environment
    observation, info = env.reset()
    episode_over = False
    total_c_loss = 0
    count = 0

    while not episode_over:
        #Choose an action based on observation data
        obs_data = np.concatenate([observation["Categories"], [observation["Roll_Count"]], observation["Dice"]])
        action = bot.act(obs_data)

        #take the action and see what happens
        next_state, reward, terminated, truncated, info = env.step(action)
        next_state_data = np.concatenate([next_state["Categories"],[next_state["Roll_Count"]],next_state["Dice"]])

        #--Reward Scaling: What stinky Copilot suggested
        if reward > 0:
            scaled_reward = reward / 25.0  # Normalize positive rewards
        else:
            scaled_reward = max(-2, reward / 50.0)  # Cap negative rewards

        if terminated and info["Score"] > 50:
            scaled_reward += (info["Score"] - 50) / 100.0  # Gradual bonus for good scores

        #--

        #apply learning algorithm given the last action
        _ , c_loss = bot.learn(obs_data,action,scaled_reward,next_state_data,(terminated or truncated))

        #update environment observation to the updated state
        observation = next_state
        all_rewards.append(scaled_reward)
        mean_rewards.append(sum(reward_buffer)/reward_buffer_size)
        total_c_loss += c_loss
        count += 1
        episode_over = terminated or truncated

    #update progressbar and results table
    b.update(s)
    results[s] = info["Score"]
    critic_loss[s] = total_c_loss / count

b.finish()
print(observation["Categories"])
env.close()

#create line to better show general performance (ideally tending upwards)
x = np.arange(steps)
fit_coeffs = np.polyfit(x,results,deg=1)
fit_line = np.polyval(fit_coeffs,x)

#plot training results and critic loss
plt.subplot(3,1,1)
plt.plot(results, label="Performance")
plt.plot(x, fit_line, label="Learning Trend", linestyle="--", color="k")
plt.axhline(y=45.635,label="Random Agent Performance",color="r")
plt.title("Bot performance")
plt.xlabel("Game Number")
plt.ylabel("Score")
plt.legend()

plt.subplot(3,1,2)
plt.plot(critic_loss)
# plt.title("Agent Critic Loss")
plt.xlabel("Game Number")
plt.ylabel("Loss")

plt.subplot(3,1,3)
plt.plot(all_rewards)
plt.plot(mean_rewards)
plt.axhline(y=0,color="r")
# plt.title("Agent Rewards")
plt.xlabel("Round Number")
plt.ylabel("Training Reward")

plt.show()
