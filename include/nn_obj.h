// Header file for neural network object definitions and functions.

#ifndef NN_OBJ_H
#define NN_OBJ_H

#include <stdint.h>

#include "error_handling.h"


// Activation function enum
typedef enum {
    NONE = 0,
    RELU = 1,
    SIGMOID = 2
} LayerActivation;

// Struct abstraction of a neural network layer.
typedef struct {
    // Flattened row-major weight matrix for the layer, has dimensions `output_size x input_size`.
    float *weights;
    // Bias vector for the layer, has length `output_size`.
    float *biases;

    // Input dimensions for the layer.
    uint32_t input_size;
    // Output dimension for the layer.
    uint32_t output_size;
    // Activation function for this layer.
    LayerActivation activation;
} Layer;

// Neural network object.
typedef struct {
    // Unique integer identifier for the nerual network.
    size_t id;

    // Networks layers represented with layer objects, has length `num_layers`.
    Layer *layers;
    // Number of layers in the network, excluding the input layer.
    uint32_t num_layers;

    // Input dimension for the network.
    uint32_t input_size;
    // Output dimension for the network.
    uint32_t output_size;

    // Size of the largest layer in the network, including input and output.
    uint32_t max_layer_size;
} NeuralNet;


// Header object for storing a layer of a neural network.
typedef struct {
    // Input dimensions for the layer.
    uint32_t input_size;
    // Output dimension for the layer.
    uint32_t output_size;
    // Activation function for this layer.
    LayerActivation activation;
} LayerHeader;


// Header object for storing a neural network.
typedef struct {
    uint32_t magic;
    
    uint32_t num_layers;
    uint32_t max_layer_size;
} NeuralNetHeader;


// Object that holds function pointers for a vector loss function and its gradient.
typedef struct {
    // Computes and returns the loss between two given vectors of a given size.
    float (*loss)(const float*, const float*, unsigned int size);

    // Computes and stores the gradient vector of the loss between the two given vectors.
    void (*gradient)(const float*, const float*, float*, unsigned int size);
} LossGradPair;


// Compute the total number of neurons in the network, excluding the input layer.
// Assume the network has a nonzero number of layers after input.
uint32_t neuroncount_neuralnet(NeuralNet *net);


// Free the the elements of the given neural network object. Do not free the object itself.
void free_neuralnet(NeuralNet *net);


/*
Initialize an empty neural network object wth the given parameters.
The object is empty, meaning its weights and biases are allocated but not filled, other member variables are initialized.

Parameters:
    `layer_sizes`: Array of integers representing the size of each layer of the network, including input and output.
    `activations`: Activation function for each layer excluding input, must be length `num_layers - 1`.
    `num_layers`: Length of `layer_sizes`, the number of layers in the network.
    `net`: Neural network object to be initialized. (output)

Returns an error if the number of layers is 0, on null pointer arguments, or on any memory allocation error. Otherwise returns `ERR_OK`.
*/
Error init_neuralnet(const uint32_t *layer_sizes, const LayerActivation *activations, uint32_t num_layers, NeuralNet *net);


/*
Create a binary or overwrite an existing one at the specified path containing the given neural network object.
A saved network bninary can be loaded with `load_neuralnet`.

Errors if the file cannot be opened, or the network has invalid data, e.g. 0 layers. Otherwise returns `ERR_OK`.
*/
Error save_neuralnet(const NeuralNet *net, const char *file);
// TODO: handle duplicate file name case

/*
Allocate and load the given saved network file into the neural network object.
The network object should not have preallocated buffers before the function call.

Returns an error if 
    the file cannot be opened, 
    the file has the wrong file marker,
    some file data is invalid e.g. `num_layers == 0`,
    or on an allocation error. 
Otherwise returns `ERR_OK`.
*/
Error load_neuralnet(NeuralNet *net, const char *file);

#endif