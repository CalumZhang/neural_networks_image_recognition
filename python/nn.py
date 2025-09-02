import numpy as np
from util import *
# do not include any more libraries here!
# do not put any code outside of functions!

# Q 3.1.2
# initialize b to 0 vector
# b should be a 1D array, not a 2D array with a singleton dimension
# we will do XW + b. 
# X be [Examples, Dimensions]
def initialize_weights(in_size,out_size,params,name=''):
    W, b = None, None

    b = np.zeros(out_size)
    lower = -np.sqrt(6/(in_size+out_size))
    upper = np.abs(lower)
    W = np.random.uniform(low = lower, high = upper, size = (in_size, out_size))
    
    params['W' + name] = W
    params['b' + name] = b

# Q 3.2.1
# x is a matrix
# a sigmoid activation function
def sigmoid(x):
    res = 1/(1+np.exp(-x))
    return res

# Q 3.2.1
def forward(X,params,name='',activation=sigmoid):
    """
    Do a forward pass

    Keyword arguments:
    X -- input vector [Examples x D]
    params -- a dictionary containing parameters
    name -- name of the layer
    activation -- the activation function (default is sigmoid)
    """
    pre_act, post_act = None, None
    # get the layer parameters
    W = params['W' + name]
    b = params['b' + name]

    # your code here
    pre_act = X@W+b
    post_act = activation(pre_act)
    

    # store the pre-activation and post-activation values
    # these will be important in backprop
    params['cache_' + name] = (X, pre_act, post_act)

    return post_act

# Q 3.2.2
# x is [examples,classes]
# softmax should be done for each row
def softmax(x):

    row_max = np.max(x, axis=1)
    x_stab = x-row_max.reshape((-1, 1))
    row_sum = np.sum(np.exp(x_stab), axis = 1)
    res = np.exp(x_stab)/row_sum.reshape((-1, 1))

    return res

# Q 3.2.3
# compute total loss and accuracy
# y is size [examples,classes]
# probs is size [examples,classes]
def compute_loss_and_acc(y, probs):
    loss, acc = None, None

    D = y.shape[0]
    loss = -np.sum(y*np.log(probs))/D
    label = np.argmax(y, axis = 1)
    pred = np.argmax(probs, axis = 1)
    acc = np.sum(label==pred)/D
    
    return loss, acc 

# we give this to you
# because you proved it
# it's a function of post_act
def sigmoid_deriv(post_act):
    res = post_act*(1.0-post_act)
    return res

# Q 3.3.1
def backwards(delta,params,name='',activation_deriv=sigmoid_deriv):
    """
    Do a backwards pass

    Keyword arguments:
    delta -- errors to backprop
    params -- a dictionary containing parameters
    name -- name of the layer
    activation_deriv -- the derivative of the activation_func
    """
    grad_X, grad_W, grad_b = None, None, None
    # everything you may need for this layer
    W = params['W' + name]
    b = params['b' + name]
    X, pre_act, post_act = params['cache_' + name]
    # your code here
    # do the derivative through activation first
    # then compute the derivative W,b, and X
    delta = delta*activation_deriv(post_act)
    grad_X = delta@np.transpose(W)
    grad_W = np.transpose(X)@delta/X.shape[0]
    grad_b = np.mean(delta, axis=0)
    
    # store the gradients
    params['grad_W' + name] = grad_W
    params['grad_b' + name] = grad_b
    return grad_X

# Q 3.4.1
# split x and y into random batches
# return a list of [(batch1_x,batch1_y)...]
def get_random_batches(x,y,batch_size):
    batches = []
    num_ex = x.shape[0]
    shuffled = np.random.permutation(num_ex)
    num_batches = num_ex//batch_size

    for i in range (num_batches):
        start, end = i*batch_size, (i+1)*batch_size
        pos = shuffled[start:end]
        x_pos = x[pos, :]
        y_pos = y[pos, :]
        batches.append((x_pos, y_pos))
        
    return batches
