// Header for neural network operations.

#ifndef NN_OPS_H
#define NN_OPS_H

#include <stdint.h>

#include "error_handling.h"
#include "nn_obj.h"


// Compute and return the result of the given activation function on the given value `x`.
float activation_dispatch(float x, LayerActivation activation);

// Compute and return the given activation function's derivative on the given value `x`.
float activation_deriv(float x, LayerActivation activation);

/*
Perform a dense feed-forward computation on the given neural network.
The input vector should be in `buffer1` when the function is called, and the result will be in `buffer1` after.
Both buffers must have length `net->max_layer_size`.
This function assumes that all dimensionality is correct between the vector and network dimensions.

Errors if any parameter is an invalid pointer, otherwise returns `ERR_OK`.

Parameters:
    `net`: Neural network object pointer.
    `buffer1/2`: Preallocated arrays, must have length `net->max_layer_size`.
                 `buffer1` should hold the input vector when called, and will hold the output vector on return.
*/
Error feed_forward(const NeuralNet *net, float *buffer1, float *buffer2);

/*

*/
Error train(
    NeuralNet *net, 
    const float *X, 
    const float *Y,
    int num_vecs,
    LossGradPair loss,
    float train_test_ratio,
    int batch_size,
    int num_epochs
);


#endif