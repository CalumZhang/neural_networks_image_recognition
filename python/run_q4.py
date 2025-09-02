import numpy as np
import scipy.io
from nn import *
import matplotlib.pyplot as plt
import matplotlib
from mpl_toolkits.axes_grid1 import ImageGrid

train_data = scipy.io.loadmat('../data/nist36_train.mat')
valid_data = scipy.io.loadmat('../data/nist36_valid.mat')

train_x, train_y = train_data['train_data'], train_data['train_labels']
valid_x, valid_y = valid_data['valid_data'], valid_data['valid_labels']

max_iters = 50
# pick a batch size, learning rate
batch_size = 3
learning_rate = 2e-2
hidden_size = 64

batches = get_random_batches(train_x,train_y,batch_size)
batch_num = len(batches)

params = {}

# initialize layers here
initialize_weights(train_x[0].shape[0], hidden_size, params, 'layer1')
initialize_weights(hidden_size, train_y[0].shape[0], params, 'output')

# with default settings, you should get accuracy > 80%
train_acc = []
train_loss = []
valid_acc  = []
valid_loss = []

for itr in range(max_iters):
    total_loss = 0
    total_acc = 0

    for xb,yb in batches:
        pass
        # training loop can be exactly the same as q2!

        # forward
        l1 = forward(xb, params, name = 'layer1')
        probs = forward(l1, params, name = 'output', activation = softmax)

        # loss
        loss, acc = compute_loss_and_acc(yb, probs)

        # add loss and accuracy to epoch totals 
        total_loss += loss/1000
        total_acc += acc*xb.shape[0]/train_x.shape[0]

        # backward
        delta1 = probs
        reara = np.arange(delta1.shape[0])
        yb_ind = np.argmax(yb, axis=1)
        delta1[reara, yb_ind]-=1
        delta2 = backwards(delta1, params, 'output', activation_deriv = linear_deriv)
        backwards(delta2, params, 'layer1')

        # apply gradient
        params['Wlayer1']-=params['grad_Wlayer1']*learning_rate
        params['blayer1']-=params['grad_blayer1']*learning_rate
        params['Woutput']-=params['grad_Woutput']*learning_rate
        params['boutput']-=params['grad_boutput']*learning_rate       


    l1 = forward(valid_x, params, name = 'layer1')
    probs = forward(l1, params, name = 'output', activation = softmax) 
    va_loss, va_acc = compute_loss_and_acc(valid_y, probs)

    train_acc.append(total_acc)
    train_loss.append(total_loss)
    valid_acc.append(va_acc)
    valid_loss.append(va_loss)

    if itr % 2 == 0:
        print("itr: {:02d} \t loss: {:.2f} \t acc : {:.2f}".format(itr,total_loss,total_acc))
        # run on validation set and report accuracy! should be above 75%
        print('Validation accuracy: ',va_acc)

if False: # view the data
    for crop in xb:
        import matplotlib.pyplot as plt
        plt.imshow(crop.reshape(32,32).T)
        plt.show()
import pickle
saved_params = {k:v for k,v in params.items() if '_' not in k}
with open('q3_weights.pickle', 'wb') as handle:
    pickle.dump(saved_params, handle, protocol=pickle.HIGHEST_PROTOCOL)


#Q4.2
epochs = np.arange(max_iters)
plt.plot(epochs, train_acc, label = 'Training Accuracy')
plt.plot(epochs, valid_acc, label = 'Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Accuracy with the Best Learning Rate')
plt.legend()
plt.savefig('4.2_best_acc.png')
plt.clf() 

plt.plot(epochs, train_loss, label = 'Training Entropy')
plt.plot(epochs, valid_loss, label = 'Validation Entropy')
plt.xlabel('Epochs')
plt.ylabel('Entropy')
plt.title('Entropy with the Best Learning Rate')
plt.legend()
plt.savefig('4.2_best_loss.png')
plt.clf() 

# # Q4.3
# final_w = params.copy()
# initialize_weights(train_x[0].shape[0], hidden_size, params, 'layer1')

# fig = plt.figure()
# grid = ImageGrid(fig, 111, nrows_ncols = (8, 8), axes_pad = 0)
# for i in range(64):
#     grid[i].imshow(np.reshape(params['Wlayer1'][:, 0], (32, 32)))
# plt.savefig('4.3_initial.png')
# plt.clf() 

# fig = plt.figure()
# grid = ImageGrid(fig, 111, nrows_ncols = (8, 8), axes_pad = 0)
# for i in range(64):
#     grid[i].imshow(np.reshape(final_w['Wlayer1'][:, i], (32, 32)))
# plt.savefig("4.3_trained.png")
# plt.clf() 


# Q4.4

confusion_matrix = np.zeros((train_y.shape[1],train_y.shape[1]))

l1 = forward(valid_x, params, name = 'layer1')
probs = forward(l1, params, name = 'output', activation = softmax) 
label = np.argmax(valid_y, axis = 1)
pred = np.argmax(probs, axis = 1)
for pred_i, label_i in zip(pred, label):
    confusion_matrix[pred_i, label_i] += 1

import string
plt.imshow(confusion_matrix,interpolation='nearest')
plt.grid(True)
plt.xticks(np.arange(36),string.ascii_uppercase[:26] + ''.join([str(_) for _ in range(10)]))
plt.yticks(np.arange(36),string.ascii_uppercase[:26] + ''.join([str(_) for _ in range(10)]))
plt.savefig('4.4.png')
