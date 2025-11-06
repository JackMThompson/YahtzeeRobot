#Yahtzee ML project - Tensorflow a2c agent
#Jack Thompson
#02/09/2025

#-------Imports-------
import keras
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp


#----------Create the agent to for learning--------
#create seperate actor and critic networks
class Critic(keras.Model):
  def __init__(self):
    super().__init__()
    self.d1 = tf.keras.layers.Dense(256,activation='relu')
    self.d2 = tf.keras.layers.Dense(256,activation='relu')
    self.v = tf.keras.layers.Dense(1, activation = None)

  def call(self, input_data):
    x = self.d1(input_data)
    x = self.d2(x)
    v = self.v(x)
    return v
    
class Actor(keras.Model):
  def __init__(self):
    super().__init__()
    self.d1 = tf.keras.layers.Dense(256,activation='relu')
    self.bn1 = tf.keras.layers.BatchNormalization()
    self.d2 = tf.keras.layers.Dense(256,activation='relu')
    self.bn2 = tf.keras.layers.BatchNormalization()
    self.d3 = tf.keras.layers.Dense(128,activation='relu') 

    #dropout layer to prevent overfitting
    self.dropout = tf.keras.layers.Dropout(0.2)

    self.a = tf.keras.layers.Dense(18,activation=None)

    
  def call(self, input_data, training=False):
    x = self.d1(input_data)
    # x = self.bn1(x)
    x = self.dropout(x, training=training)
    x = self.d2(x)
    # x = self.bn2(x)
    x = self.dropout(x, training=training)
    x = self.d3(x)
    a = self.a(x)
    return a

#create agent class combining the actor and critic elements
class Agent():
    def __init__(self,gamma, actor_l_rate, critic_l_rate, entropy_coef, grad_clip_lim, actor_decay_steps, actor_decay_rate):
        self.gamma = gamma

        #specify actor and critic optimisers
        self.actor_opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=actor_l_rate,
            decay_steps=actor_decay_steps,
            decay_rate=actor_decay_rate
          )
        )
        # self.actor_opt = keras.optimizers.Adam(learning_rate=actor_l_rate)
        self.critic_opt = keras.optimizers.Adam(learning_rate=critic_l_rate)

        #entropy coefficient to increase/decrease exploration
        self.entropy_coef = entropy_coef

        #gradient clipping limit to reduce overcorrections
        self.grad_clip_lim = grad_clip_lim

        #establish actor and critic instances 
        self.actor = Actor()
        self.critic = Critic()

    def act(self, state):
        #forward pass through the actor network
        act_output = self.actor(np.array([state]))
        act_array = act_output.numpy()[0] #convert tensor in 1d array
        #dice reroll flags - FIRST 5 LOGITS
        dice_probs = tf.sigmoid(act_array[:5]).numpy()
        dice_actions = np.random.binomial(1, dice_probs)
        #category selection - REMAINING 13 LOGITS
        #uses action masking to aid the network into making rule-abiding decisions
        cat_logits = act_array[5:]
        mask = (state[:13] == -1)                      #create mask of all filled (and thus invalid) category options
        cat_logits = tf.where(mask, cat_logits, tf.float32.min)    #apply mask to logits (add -inf to all invalid options)
        cat_dist = tfp.distributions.Categorical(logits=cat_logits)
        best_category_idx = cat_dist.sample().numpy()

        output = np.append(dice_actions, best_category_idx)
        output = output.astype('i')
        return output

    def actor_loss(self, logits, action, td, state):
        # Dice reroll flags (first 5): Bernoulli
        dice_logits = logits[:5]
        dice_actions = action[:5]
        dice_dist = tfp.distributions.Bernoulli(logits=dice_logits)
        dice_log_prob = tf.reduce_sum(dice_dist.log_prob(dice_actions), axis=-1)

        # Category selection (last 13): Categorical
        cat_logits = logits[5:]
        mask = (state[0, :13] == -1)                      #create mask of all filled (and thus invalid) category options
        cat_logits = tf.where(mask, cat_logits, tf.float32.min)        #apply mask to logits (add -inf to all invalid options)

        cat_actions = tf.cast(action[5], tf.int32)
        cat_dist = tfp.distributions.Categorical(logits=cat_logits)
        cat_log_prob = cat_dist.log_prob(cat_actions)

        #total log prob for dice roll and category selection combined
        total_log_prob = dice_log_prob + cat_log_prob

        #subtract entropy bonus from the loss
        dice_entropy = dice_dist.entropy()
        cat_entropy = cat_dist.entropy()
        entropy_bonus = self.entropy_coef * (dice_entropy + cat_entropy)
        loss = -tf.reduce_mean(total_log_prob * tf.squeeze(td)) - entropy_bonus

        return loss

    def learn(self, state, action, reward, next_state, done):
        state = np.array([state])
        next_state = np.array([next_state])

        with tf.GradientTape() as tape1, tf.GradientTape() as tape2:
            p = self.actor(state, training=True)
            v =  self.critic(state,training=True)
            vn = self.critic(next_state, training=True)
            td = reward + (self.gamma * vn * (1 - int(done))) - v
            a_loss = self.actor_loss(p[0], action, td, state)
            c_loss = td**2
        grads1 = tape1.gradient(a_loss, self.actor.trainable_variables)
        grads2 = tape2.gradient(c_loss, self.critic.trainable_variables)
        
        #clip gradients (to moderate overenthusiastic adustments)
        grads1 = [tf.clip_by_norm(g, self.grad_clip_lim) for g in grads1]
        grads2 = [tf.clip_by_norm(g, self.grad_clip_lim) for g in grads2]

        #apply gradients to both actor and critic networks
        self.actor_opt.apply_gradients(zip(grads1, self.actor.trainable_variables))
        self.critic_opt.apply_gradients(zip(grads2, self.critic.trainable_variables))
        return a_loss, c_loss

if __name__ == "__main__":
   #----------Check Library Configs----------
    print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

    if tf.config.list_physical_devices('GPU'):
        print("TensorFlow **IS** using the GPU")
    else:
        print("TensorFlow **IS NOT** using the GPU")