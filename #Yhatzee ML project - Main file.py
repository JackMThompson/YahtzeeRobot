#Yhatzee ML project - Main file
#Jack Thompson
#02/09/2025

#-------Imports-------
from typing import Optional
from venv import create
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import keras
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

import os
import time
import progressbar
import matplotlib.pyplot as plt

#----------Check Library Configs----------
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

if tf.config.list_physical_devices('GPU'):
  print("TensorFlow **IS** using the GPU")
else:
  print("TensorFlow **IS NOT** using the GPU")

#----------Create the environment-----------

class YahtzeeEnv(gym.Env):

    def __init__(self):

        # Create internal stores for categories, roll number, and dice
        self.categories = np.ones(13, dtype=np.int32) * -1
        self.roll_count = 1
        self.dice = np.ones(5, dtype=np.int32)
        self.np_random, _ = gym.utils.seeding.np_random(None)  # Always initialize random seed

        #Create observation space. Format [13 categories, roll number, 5 dice values]
        self.observation_space = gym.spaces.Dict({
            "Categories": gym.spaces.Box(low=-1, high=100, shape=(13,), dtype=np.int32),
            "Roll_Count": gym.spaces.Discrete(4),
            "Dice": gym.spaces.Box(low=1, high=6, shape=(5,), dtype=np.int32)
        })

        #Create action space. Format [5 dice to rereoll flag (will immediately override category selection), which category index will be selected and filed]
        self.action_space = gym.spaces.MultiDiscrete([2, 2, 2, 2, 2, 13])
    
    def _get_obs(self):
        #return current observations of categories and dice
        return{"Categories":self.categories,"Roll_Count":self.roll_count,"Dice":self.dice}
    
    def _get_info(self):
        # Calculate the sum of all filled categories
        cat_score = np.sum(self.categories[self.categories >= 0])
        # Calculate the sum of the upper section (categories 0-5)
        upper_score = np.sum(self.categories[:6][self.categories[:6] >= 0])
        # Award bonus if upper section score is at least 63
        bonus = 35 if upper_score >= 63 else 0
        return {"Score": int(cat_score + bonus)}
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)  # Only reseed if seed is given

        #Set all catergories values to unfilled (-1), roll number to 1, and roll initial dice
        self.categories = np.ones(13, dtype=np.int32) * -1
        self.roll_count = 1
        self.dice = self.np_random.integers(1, 7, size=5, dtype=np.int32)

        #prepare and return environment observations and information
        observation = self._get_obs()
        info = self._get_info()
        return(observation,info)
    
    def check_for_reroll(self, action):
        scoring = True
        for die in range(5):
                if action[die] == 1:
                    self.dice[die] = self.np_random.integers(1, 7)
                    #indicate that scoring will not occur since dice have been rolled
                    scoring = False
        return(scoring)
    
    def score_category(self,idx,prior):
        #If scoring is required, score current dice if valid
        if self.categories[idx] >= 0:    #if category is already filled:
            reward = -500
            terminated = False
            truncated = True
            return(terminated,truncated,reward)
        
        #If category is unfilled, fill it according to Yahtzee scoring
        match idx:
            case 0:
                #count all instances of die = 1 
                self.categories[0] = np.count_nonzero(self.dice == 1)
            case 1:
                #count all instances of die = 2 
                self.categories[1] = np.count_nonzero(self.dice == 2)*2
            case 2:
                #count all instances of die = 3
                self.categories[2] = np.count_nonzero(self.dice == 3)*3
            case 3:
                #count all instances of die = 4 
                self.categories[3] = np.count_nonzero(self.dice == 4)*4
            case 4:
                #count all instances of die = 5 
                self.categories[4] = np.count_nonzero(self.dice == 5)*5
            case 5:
                #count all instances of die = 6 
                self.categories[5] = np.count_nonzero(self.dice == 6)*6
            case 6:
                #check for 3 of a kind
                for die in range(0,2):
                    if (np.count_nonzero(self.dice == self.dice[die])>=3):
                        self.categories[6] = np.sum(self.dice)
                        break
                #otherwise assign 0
                self.categories[6] = 0
            case 7:
                #check for 4 of a kind
                for die in range(0,1):
                    if (np.count_nonzero(self.dice == self.dice[die])>=4):
                        self.categories[7] = np.sum(self.dice)
                        break
                #otherwise assign 0
                self.categories[7] = 0
            case 8:
                #check for full house
                self.dice = np.sort(self.dice)
                if ((self.dice[0] == self.dice[2]) and (self.dice[3]==self.dice[4])) or ((self.dice[0] == self.dice[1]) and (self.dice[2]==self.dice[4])):
                    self.categories[8] = 25
                else:
                    self.categories[8] = 0
            case 9:
                #check for small straight
                self.dice = np.sort(self.dice)
                consec_count = 0
                for die in range(1,4):
                    if self.dice[die] - self.dice[die-1] == 1:  #if consecutive, add to count
                        consec_count += 1
                #score if valid
                if consec_count >= 3:
                    self.categories[9] = 30
                else:
                    self.categories[9] = 0
            case 10:
                #check for large straight
                self.dice = np.sort(self.dice)
                consec = True
                for die in range(1,4):
                    if self.dice[die] - self.dice[die-1] != 1:  #if 2 dice are not consecutive, set flag to false
                        consec = False
                #Score if valid
                if consec:
                    self.categories[10] = 40
                else:
                    self.categories[10] = 0
            case 11:
                #check for yahtzee
                if np.count_nonzero(self.dice == self.dice[0])==5:
                    self.categories[11] = 50
                else:
                    self.categories[11] = 0
            case 12:
                #sum dice for chance
                self.categories[12] = np.sum(self.dice)
            case _:
                #Throw error
                raise Exception("Invalid category provided")
        
        #check if termination condition has been met (all categories have been filled out)
        if np.count_nonzero(self.categories==-1)==0:
            #game has ended
            reward = self._get_info()["Score"]
            terminated = True
            truncated = False
        else:
            #game has not yet finished
            reward = self._get_info()["Score"]
            terminated = False
            truncated = False
        
        return(terminated,truncated,reward)
    
    def step(self, action):
        #Check for dice reroll. Check it is allowed (roll_count < 3) and which ones to reroll
        scoring = True
        if self.roll_count < 3:
            scoring = self.check_for_reroll(action)
        
        if scoring == False:
            #increment roll count
            self.roll_count += 1

            #indicate round has not yet ended
            reward = 0
            terminated = False
            truncated = False
        else:
            #If scoring is required, score current dice if valid
            idx = int(action[5])
            prior_total = self._get_info()["Score"]
            terminated,truncated,reward = self.score_category(idx,prior_total)
                    
            #reset roll count and randomise all dice for the next round
            self.roll_count = 1
            self.dice = self.np_random.integers(1,7,size=5,dtype=np.int32)
            
        #take updated state observations
        observation = self._get_obs()
        info = self._get_info()

        #return values
        return observation, reward, terminated, truncated, info
    

# Register the environment to use gym.make()
gym.register(
    id="gymnasium_env/Yahtzee-v0",
    entry_point=YahtzeeEnv,
    max_episode_steps=300,  # Prevent infinite episodes
)

#Check environment for errors
test_env = gym.make("gymnasium_env/Yahtzee-v0")
try:
    check_env(test_env.unwrapped)
    print("No issues with environment detected")
except Exception as e:
    print(f"Environment has issues: {e}")

print("---------------Checks Completed-------------")

env = gym.make("gymnasium_env/Yahtzee-v0")
# Reset environment to start a new episode
observation, info = env.reset()
print(f"Starting observation: {observation}")

#----------Create the agent to for learning--------
#create seperate actor and critic networks
class Critic(keras.Model):
  def __init__(self):
    super().__init__()
    self.d1 = tf.keras.layers.Dense(200,activation='relu')
    self.d2 = tf.keras.layers.Dense(200,activation='relu')
    self.v = tf.keras.layers.Dense(1, activation = None)

  def call(self, input_data):
    x = self.d1(input_data)
    x = self.d2(x)
    v = self.v(x)
    return v
    
class Actor(keras.Model):
  def __init__(self):
    super().__init__()
    self.d1 = tf.keras.layers.Dense(200,activation='relu')
    self.d2 = tf.keras.layers.Dense(200,activation='relu')
    self.a = tf.keras.layers.Dense(18,activation=None)

  def call(self, input_data):
    x = self.d1(input_data)
    x = self.d2(x)
    a = self.a(x)
    return a

#create agent class combining the actor and critic elements
class Agent():
    def __init__(self,gamma = 0.2):
        self.gamma = gamma

        #specify actor and critic optimisers
        self.actor_opt = keras.optimizers.Adam(learning_rate=5e-4)
        self.critic_opt = keras.optimizers.Adam(learning_rate=5e-4)

        #establish actor and critic instances 
        self.actor = Actor()
        self.critic = Critic()

    def act(self, state):
        act_output = self.actor(np.array([state]))
        act_array = act_output.numpy()[0]
        # Dice reroll flags
        dice_probs = tf.sigmoid(act_array[:5]).numpy()
        dice_actions = np.random.binomial(1, dice_probs)
        # Category selection
        cat_logits = act_array[5:]
        cat_dist = tfp.distributions.Categorical(logits=cat_logits)
        best_category_idx = cat_dist.sample().numpy()
        output = np.append(dice_actions, best_category_idx)
        output = output.astype('i')
        return output

    def actor_loss(self, logits, action, td):
        # Dice reroll flags (first 5): Bernoulli
        dice_logits = logits[:5]
        dice_actions = action[:5]
        dice_dist = tfp.distributions.Bernoulli(logits=dice_logits)
        dice_log_prob = tf.reduce_sum(dice_dist.log_prob(dice_actions), axis=-1)

        # Category selection (last 13): Categorical
        cat_logits = logits[5:]
        cat_actions = tf.cast(action[5], tf.int32)
        cat_dist = tfp.distributions.Categorical(logits=cat_logits)
        cat_log_prob = cat_dist.log_prob(cat_actions)

        #total log prob for dice roll and category selection combined
        total_log_prob = dice_log_prob + cat_log_prob

        #policy for gradient loss
        loss = -tf.reduce_mean(total_log_prob * tf.squeeze(td))
        return loss

    def learn(self, state, action, reward, next_state, done):
        state = np.array([state])
        next_state = np.array([next_state])
        with tf.GradientTape() as tape1, tf.GradientTape() as tape2:
            p = self.actor(state, training=True)
            v =  self.critic(state,training=True)
            vn = self.critic(next_state, training=True)
            td = reward + (self.gamma*vn) - v
            a_loss = self.actor_loss(p[0], action, td)
            c_loss = td**2
        grads1 = tape1.gradient(a_loss, self.actor.trainable_variables)
        grads2 = tape2.gradient(c_loss, self.critic.trainable_variables)
        self.actor_opt.apply_gradients(zip(grads1, self.actor.trainable_variables))
        self.critic_opt.apply_gradients(zip(grads2, self.critic.trainable_variables))
        return a_loss, c_loss

bot = Agent()
steps = 1500               #number of games the agent will play
results = np.zeros(steps)   #spot to store game performance during training
critic_loss = np.zeros(steps)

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
    total_reward = 0
    total_c_loss = 0
    count = 0

    while not episode_over:
        #Choose an action based on observation data
        obs_data = np.concatenate([observation["Categories"], [observation["Roll_Count"]], observation["Dice"]])
        action = bot.act(obs_data)

        #take the action and see what happens
        next_state, reward, terminated, truncated, info = env.step(action)
        # print("Reward achieved:{}".format(reward))
        next_state_data = np.concatenate([next_state["Categories"],[next_state["Roll_Count"]],next_state["Dice"]])
        
        #apply learning algorithm given the last action
        _ , c_loss = bot.learn(obs_data,action,reward,next_state_data,(terminated or truncated))

        #update environment observation to the updated state
        observation = next_state
        total_reward += reward
        total_c_loss += c_loss
        count += 1
        episode_over = terminated or truncated

    #update progressbar and results table
    b.update(s)
    results[s] = total_reward
    critic_loss[s] = total_c_loss / count

b.finish()
print(observation["Categories"])
env.close()

#plot training results and critic loss
plt.subplot(2,1,1)
plt.plot(results)
plt.title("Bot performance")
plt.xlabel("Game Number")
plt.ylabel("Score")

plt.subplot(2,1,2)
plt.plot(critic_loss)
plt.title("Agent Critic Loss")
plt.xlabel("Game Number")
plt.ylabel("Loss")
plt.show()
