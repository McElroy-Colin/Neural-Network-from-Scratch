// Header file for debugging utilities.

#ifndef DEBUG_H
#define DEBUG_H

#include <stdint.h>
#include <stdlib.h>

#include "error_handling.h"
#include "nn_obj.h"


/*
Allocate and load a random neural network.
The network is random, meaning its weights and biases are randomly generated in the range `[min, max]`.
The network structure is not random, as it is determined by `layer_sizes`, `activations`, and `num_layers`.

Parameters:
    `layer_sizes`: Array of integers representing the size of each layer of the network, including input and output.
    `activations`: Activation function for each layer excluding input, must be length `num_layers - 1`.
    `num_layers`: Length of `layer_sizes`, the number of layers in the network.
    `min`/`max`: Floating point range to generate weights and biases within, i.e. all values will be in `[min, max]`.
    `net`: Neural network object to be initialized. (output)

Returns an error for null pointer arguments, an invalid float range/layer count, or on an allocation error. Otherwise returns `ERR_OK`.
*/
Error init_random_neuralnet(
    const uint32_t *layer_sizes, 
    const LayerActivation *activations, 
    uint32_t num_layers, 
    float min, float max,
    NeuralNet *net
);


/*
Display the given neural network to the given file stream.
Neurons are visually represented by the given character.

Return an error for invalid pointer arguments or a print failure. Otherwise return `ERR_OK`.
*/
Error disp_neuralnet(NeuralNet *net, FILE *fstream, char neuron_shape);


/*
Compare the given networks, place `1` in the `out` parameter if they are equal, otherwise place `0`.
Optionally print the first found unequal data if the networks are different.
    Note, printed data is 1-indexed, meaning `weight (2,4)` is `weights[1][3]`.

Parameters:
    `net1`: First network to compare.
    `net2`: Second network to compare.
    `out`: Output boolean, set to `1` if `net1 == net2`, otherwise `0`.
    `verbose`: Pass as `0` to avoid printing inequality information, otherwise pass as `1`.
    `f`: File stream to print verbose data to, can be `NULL` if `verbose` is `0`.

Return an error for uninitalized argument pointers or on a print failure. Otherwise return `ERR_OK`.
*/
Error nerualnet_isequal(const NeuralNet *net1, const NeuralNet *net2, int *out, int verbose, FILE *f);


#endif