// Source code file for debugging utilities.

#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "debug.h"
#include "logger.h"
#include "nn_obj.h"


/* 
Fill an array of length `length` containing random floats between `min` and `max` inclusive.
Note, this function uses `rand()`, so it will always generate the same values if ran multiple times.
Set a seed with `srand((unsigned int)time(NULL));` to ensure unique values on each program execution.

Parameters:
    `length`: Size of the array to fill, i.e. number of floats to generate.
    `min`: Minimum value for floats, can be negative.
    `max`: Maximum value for floats, can be negative.
    `arr`: Preallocated output array to fill, must have length `length`. (output)

Returns an error for an invalid range or on unitialized output parameter. Otherwise returns `ERR_OK`.
*/
static Error _load_random_floats(size_t length, float min, float max, float* arr) {
    if (min >= max) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "min must be less than max, got [%f, %f]", min, max);
    } else if (!arr) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized output array for random float generation");
    }

    for (size_t i = 0; i < length; i++) {
        // Get a scale value between [0, 1], then expand it to be between `min` and `max`.
        float scale = (float)rand() / (float)RAND_MAX;
        arr[i] = min + scale*(max - min);
    }

    return ERR_OK;
}


Error init_random_neuralnet(
    const uint32_t *layer_sizes, 
    const LayerActivation *activations, 
    uint32_t num_layers, 
    float min, float max,
    NeuralNet *net
) {

    log_msg(INFO, "Initializing random neural network");

    // Initialize an empty neural network.
    Error err = init_neuralnet(layer_sizes, activations, num_layers, net);
    if (err.code) {
        return err;
    }

    // Randomly initialize weights and biases of each layer.
    for (int l = 0; l < net->num_layers; l++) {
        Layer *layer = &(net->layers[l]);
        uint32_t layer_numweights = layer->output_size*layer->input_size;


        pend_log(DEBUG, "NN %zu, layer %d: generating %d random weights", net->id, l, layer_numweights);

        err = _load_random_floats(layer_numweights, min, max, layer->weights);
        resolve_pend(err.code);
        if (err.code) {
            free_neuralnet(net);
            return err;
        }


        pend_log(DEBUG, "NN %zu, layer %d: generating %d random biases", net->id, l, layer->output_size);

        err = _load_random_floats(layer->output_size, min, max, layer->biases);
        resolve_pend(err.code);
        if (err.code) {
            free_neuralnet(net);
            return err;
        }
    }

    log_msg(INFO, "Initialized random neural network %zu", net->id);

    return ERR_OK;
}


// Return a string representation of the given activation function
static const char *_activation_str(LayerActivation activation) {
    switch (activation) {
        case NONE:
            return "";
        case RELU:
            return "RELU";
        case SIGMOID:
            return "SIGMOID";
        default:
            return "UNKNOWN";
    }
}


// Return the length (excluding null-terminator) of the string repesentation of the given activation function.
static int _activation_strlen(LayerActivation activation) {
    switch (activation) {
        case NONE:
            return 0;
        case RELU:
            return 4;
        case SIGMOID:
            return 7;
        default:
            return 7;
    }
}


//
#define NEURON_SPACING_SIZE 8
#define NEURON_SPACING "        "

// Print the spacing of neurons for displaying a neural net to the given file stream using the current layer's activation string length.
// Return an error on a print fail or invalid arguments. Otherwise return `ERR_OK`.
static Error _print_neuron_spacing(int activation_strlen, char *disp_str, int max_size) { // TODO: will have to print to the string...
    if (activation_strlen < 0) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "negative activation string length when printing neuron spacing");
    } else if (!disp_str) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized string when printing neuron spacing");
    }
    
    if (snprintf(disp_str, max_size, NEURON_SPACING) < 0) {
        goto print_error;
    }
    for (int i = 0; i < activation_strlen; i++) {
        if (snprintf(disp_str + NEURON_SPACING_SIZE + i, max_size - i, " ") < 0) {
            goto print_error;
        }
    }

    return ERR_OK;

    print_error:
        return init_error(ERR_STDFUN, __FILE__, __LINE__, "snprintf failure printing neuron spacing");
}


//
#define LAYER_DELIMITER_SIZE 9
#define LAYER_ACT_DELIMITER "%c  --%s->  "

// TODO: Make this all print to an allocated string first, then print all at once...
Error disp_neuralnet(NeuralNet *net, FILE *fstream, char neuron_shape) {
    log_msg(INFO, "Displaying neural network %zu with neuron char %c", net->id, neuron_shape);

    if (!net) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized neural network pointer to display");
    } else if (!fstream) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized file stream to display network to");
    }

    log_msg(DEBUG, "NN %zu, computing display buffer size", net->id);

    // Compute the width and total length of the network's display string.
    int disp_str_width = 0;
    for (uint32_t l = 0; l < net->num_layers; l++) {
        // `+ 9` to include "  --->  " and the neurons themselves.
        disp_str_width += _activation_strlen(net->layers[l].activation) + LAYER_DELIMITER_SIZE;
    }

    // Include 3 lines above and below the display, hence `+ 6`
    int disp_str_size = disp_str_width*((int)net->max_layer_size + 6);


    pend_log(DEBUG, "NN %zu, allocating dispay string of length %d", net->id, disp_str_size);

    // Allocate a display string buffer
    char *disp_str = malloc(sizeof(char)*disp_str_size);
    int failed = !disp_str;
    resolve_pend(failed);
    if (failed) {
        return init_error(ERR_ALLOC, __FILE__, __LINE__, "error allocating string of length %d", disp_str_size);
    }


    pend_log(DEBUG, "NN %zu, allocating %d display offsets", net->id, net->num_layers + 1);

    // Allocate an array of offsets for each layer, which is the number of empty rows to print before the layer's neurons.
    uint32_t *layer_offsets = malloc(sizeof(uint32_t)*(net->num_layers + 1));
    failed = !layer_offsets;
    resolve_pend(failed);
    if (failed) {
        return init_error(ERR_ALLOC, __FILE__, __LINE__, "error allocating %d layer offsets", net->num_layers + 1);
    }


    log_msg(DEBUG, "NN %zu, computing %d display offsets", net->id, net->num_layers + 1);

    // Compute the vertical offsets of each layer.
    layer_offsets[0] = (uint32_t)ceil((double)(net->max_layer_size - net->input_size) / 2.0);
    for (int l = 1; l <= net->num_layers; l++) {
        layer_offsets[l] = (uint32_t)ceil((double)(net->max_layer_size - net->layers[l - 1].output_size) / 2.0);
    }

    // Compute the vertical offset to center each layer vertically with the largest one.
    uint32_t middle_offset = (uint32_t)ceil((double)net->max_layer_size / 2.0);

    if (fprintf(fstream, "\n") < 0) {
        goto print_error;
    }

    char *disp_str_original = disp_str;

    // Traverse vertically in the outer loop.
    for (uint32_t n = 0; n < net->max_layer_size; n++) {
        uint32_t curr_layer_size = net->input_size;

        //
        int curr_horiz_offset = 0;

        // Traverse horizontally, spacing out each layer's neurons and labeling activations.
        for (uint32_t l = 0; l < net->num_layers; l++) {
            // Get the current layer's output activation display string.
            const char *activation_str = _activation_str(net->layers[l].activation);
            int activation_strlen = _activation_strlen(net->layers[l].activation);

            // Print a neuron when necessary for the current layer, display the activation on the vertical centerline.
            if ((n >= layer_offsets[l]) && (n < (layer_offsets[l] + curr_layer_size))) {
                if (n == middle_offset) {
                    if (snprintf(
                            disp_str + curr_horiz_offset, 
                            disp_str_size - curr_horiz_offset, 
                            LAYER_ACT_DELIMITER, 
                            neuron_shape, 
                            activation_str) < 0) {

                        goto print_error;
                    }
                } else {
                    if (snprintf(disp_str + curr_horiz_offset, disp_str_size - curr_horiz_offset, "%c", neuron_shape) < 0) {
                        goto print_error;
                    }

                    // pm 1 for the char printed above... TODO
                    Error err = _print_neuron_spacing(activation_strlen, disp_str + curr_horiz_offset + 1, disp_str_size - curr_horiz_offset - 1);
                    if (err.code) {
                        return err;
                    }
                }
            } else {
                if (snprintf(disp_str + curr_horiz_offset, disp_str_size - curr_horiz_offset, " ") < 0) {
                    goto print_error;
                }

                Error err = _print_neuron_spacing(activation_strlen, disp_str + curr_horiz_offset, disp_str_size - curr_horiz_offset);
                if (err.code) {
                    return err;
                }
            }

            // Retrieve the next layer size for the next iteration.
            curr_layer_size = net->layers[l].output_size;
            //
            curr_horiz_offset += LAYER_DELIMITER_SIZE + activation_strlen;
        }

        if (fprintf(fstream, "\n") < 0) { // TODO
            goto print_error;
        }

        disp_str += disp_str_width;
    }

    if (snprintf(disp_str, 12, "\n") < 0) { // temp
        goto print_error;
    }

    #undef layer_activation_delimeter_size

    free(layer_offsets);
    return ERR_OK;

    print_error:
        free(layer_offsets);
        return init_error(ERR_STDFUN, __FILE__, __LINE__, "fprintf failure displaying neural net, check file stream to display to");
}


Error nerualnet_isequal(const NeuralNet *net1, const NeuralNet *net2, int *out, int verbose, FILE *f) {
    if (!net1) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized first network pointer given for equality check");
    } else if (!net1) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized second network pointer given for equality check");
    } else if (verbose && (!f)) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized file stream pointer given for verbose (value %d) equality check", verbose);
    }

    const char *const notequal_str = "Networks NOT EQUAL\n";
    const char *const net_delimeter_str = "  |  ";

    // Default the comaprison to false.
    *out = 0;

    // Check some network parameters.
    if (net1->num_layers != net2->num_layers) {
        if (verbose &&
            (fprintf(f, "%snet1: %d layers%snet2: %d layers\n", notequal_str, net1->num_layers, net_delimeter_str, net2->num_layers) < 0)) {
                goto print_error;
        }
        return ERR_OK;
    } else if (net1->max_layer_size != net2->max_layer_size) {
        if (verbose &&
            (fprintf(f, "%snet1 largest layer: %d neurons%snet2 largest layer: %d neurons\n", notequal_str, net1->max_layer_size, net_delimeter_str, net2->max_layer_size) < 0)) { 
            goto print_error;
        }
        return ERR_OK;
    } else if (net1->input_size != net2->input_size) {
        if (verbose &&
            (fprintf(f, "%snet1 input: %d neurons%snet2 input: %d neurons\n", notequal_str, net1->input_size, net_delimeter_str, net2->input_size) < 0)) {
            goto print_error;
        }
        return ERR_OK;
    }

    // Check the structure of each layer first before comparing weights/biases.
    for (uint32_t l = 0; l < net1->num_layers; l++) {
        Layer *net1_layer = &(net1->layers[l]);
        Layer *net2_layer = &(net2->layers[l]);

        if (net1_layer->output_size != net2_layer->output_size) {
            if (verbose && 
                (fprintf(f, "%snet1 layer %d size: %d neurons%snet2 layer %d size: %d neurons\n", 
                    notequal_str, l + 1, net1_layer->output_size, net_delimeter_str, l + 1, net2_layer->output_size) < 0)) {
                goto print_error;
            }
            return ERR_OK;
        } else if (net1_layer->activation != net2_layer->activation) {
            if (verbose && 
                (fprintf(f, "%snet1 layer %d activation: %s%snet2 layer %d activation: %s\n", 
                    notequal_str, l + 1, _activation_str(net1_layer->activation), 
                    net_delimeter_str, l + 1, _activation_str(net2_layer->activation)) < 0)) {
                goto print_error;
            }
            return ERR_OK;
        }
    }

    // Compare weights/biases if all structural parameters are equal.
    for (uint32_t l = 0; l < net1->num_layers; l++) {
        Layer *net1_layer = &(net1->layers[l]);
        Layer *net2_layer = &(net2->layers[l]);

        uint32_t num_layer_weights = net1_layer->output_size*net1_layer->input_size;

        // Compare biases
        for (uint32_t b = 0; b < net1_layer->output_size; b++) {
            if (net1_layer->biases[b] != net2_layer->biases[b]) {
                if (verbose &&
                    (fprintf(f, "%snet1 layer %d, bias %d: %f%snet2 layer %d, bias %d: %f\n", 
                        notequal_str, l + 1, b + 1, net1_layer->biases[b], net_delimeter_str, l + 1, b + 1, net2_layer->biases[b]) < 0)) {
                    goto print_error;
                }
                return ERR_OK;
            }
        }

        // Compare weights
        for (uint32_t w = 0; w < num_layer_weights; w++) {
            if (net1_layer->weights[w] != net2_layer->weights[w]) {
                if (verbose &&
                    (fprintf(f, "%snet1 layer %d, weight (%d,%d): %f%snet2 layer %d, weight (%d,%d): %f\n", 
                        notequal_str, l + 1, (w / net1_layer->input_size) + 1, (w % net1_layer->input_size) + 1, net1_layer->weights[w], 
                        net_delimeter_str, l + 1, (w / net2_layer->input_size) + 1, (w % net2_layer->input_size) + 1, net2_layer->weights[w]) < 0)) {
                    goto print_error;
                }
                return ERR_OK;
            }
        }
    }

    *out = 1;
    return ERR_OK;

    print_error:
        return init_error(ERR_STDFUN, __FILE__, __LINE__, "fprintf failure during verbose network comparison, check file stream");

}
