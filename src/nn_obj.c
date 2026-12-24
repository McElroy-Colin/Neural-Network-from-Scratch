// Source code file for neural networks object structures and functions.

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "logger.h"
#include "nn_obj.h"

// "NNET" in hex as a magic uint32_t for save files.
#define MAGIC 0x4E4E4554u

// Neural network IDs are incremented as new networks are created.
static size_t next_neuralnet_id = 0;


uint32_t neuroncount_neuralnet(NeuralNet *net) {
    uint32_t neuron_count = 0;
    for (uint32_t i = 0; i < net->num_layers; i++) {
        // Use output size to exclude the input layer.
        neuron_count += net->layers[i].output_size;
    }

    return neuron_count;
}

// Free the elements of the given layer. Do not free the layer object itself.
static void _free_layer(Layer *layer) {
    free(layer->weights);
    free(layer->biases);

    return;
}


// Free the first `idx` layers in the given array, then free the array itself. 
// This includes freeing those layers' weights and biases.
static void _free_idx_layers(Layer *layers, uint32_t idx) {
    for (uint32_t i = 0; i < idx; i++) {
        _free_layer(&(layers[i]));
    }

    free(layers);
    return;
}


void free_neuralnet(NeuralNet *net) {
    log_msg(DEBUG, "freeing NN %zu", net->id);

    for (uint32_t i = 0; i < net->num_layers - 1; i++) {
        _free_layer(&(net->layers[i]));
        log_msg(DEBUG, "NN %zu, freed layer %d: %d -> %d",
                net->id, i, net->layers[i].input_size, net->layers[i].output_size);
    }

    free(net->layers);

    log_msg(DEBUG, "freed NN %zu", net->id);

    return;
}


/*
Initialize a layer object and allocate memory for its buffers.
After initialization, the layer object will have allocated but empty weights and biases.

Parameters:
    `input_size`: Length of input vector to this layer, must be >0.
    `output_size`: Length of output from this layer, must be >0.
    `activation`: Activation function for the layer.
    `layer`: Output object to be initialized. (output)

Returns an error object representing the status of the call.
Errors are recorded when the input or output sizes are 0, or on a memory allocation error.
*/
static Error _init_layer(uint32_t input_size, uint32_t output_size, LayerActivation activation, Layer *layer) {
    if (input_size == 0) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "network layer expects a positive input dimension, given %d", input_size);
    } else if (output_size == 0) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "network layer expects a positive output dimension, given %d", output_size);
    }

    // Initialize each element of the layer object.
    layer->input_size = input_size;
    layer->output_size = output_size;
    layer->activation = activation;
    layer->weights = malloc(sizeof(float)*output_size*input_size);
    if (!layer->weights) {
        return init_error(ERR_ALLOC, __FILE__, __LINE__, "failed to allocate weight matrix of dimension %dx%d", output_size, input_size);
    }

    layer->biases = malloc(sizeof(float)*output_size);
    if (!layer->biases) {
        free(layer->weights);
        return init_error(ERR_ALLOC, __FILE__, __LINE__, "failed to allocate %d biases", output_size);
    }

    return ERR_OK;
}


Error init_neuralnet(const uint32_t *layer_sizes, const LayerActivation *activations, uint32_t num_layers, NeuralNet *net) {
    // Assign the current network ID and increment its global counter for the next network.
    net->id = next_neuralnet_id++;

    log_msg(INFO, "Initializing neural network with ID %zu", net->id);
    
    if (!layer_sizes) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized layers array");
    } else if (!activations) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized activations array");
    } else if (num_layers == 0) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "neural network expects 2 or more layers, given %d", num_layers);
    } else if (!net) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized neural network pointer");
    }

    // Input layer is not included in the network's layer count.
    net->num_layers = num_layers - 1;
    net->input_size = layer_sizes[0];
    net->output_size = layer_sizes[num_layers - 1];
    
    net->layers = malloc(sizeof(Layer)*net->num_layers);
    if (!net->layers) {
        return init_error(ERR_ALLOC, __FILE__, __LINE__, "failed to allocate %d layer objects", num_layers - 1);
    }

    // Populate the network's layer array and find the maximum layer size.
    uint32_t max_layer = layer_sizes[0];
    for (uint32_t i = 1; i < num_layers; i++) {
        pend_log(DEBUG, "NN %zu, initializing layer %d: %d -> %d",
                net->id, i - 1, layer_sizes[i - 1], layer_sizes[i]);

        Error err = _init_layer(layer_sizes[i - 1], layer_sizes[i], activations[i - 1], &(net->layers[i - 1]));
        
        // Resolve logs for layer initialization and handle errors.
        resolve_pend(err.code);
        if (err.code) {
            _free_idx_layers(net->layers, i - 1);
            return err;
        }

        if (max_layer < layer_sizes[i]) {
            max_layer = layer_sizes[i];
        }
    }
    net->max_layer_size = max_layer;

    log_msg(INFO, "Initialized neural network %zu", net->id);

    return ERR_OK;
}


/*
Note, saving and loading is machine specific, since reading data written using big endian storage would be incorrect on a little endian machine.
For now, it is fine to only load networks that were saved on the same machine.
The solution would be to replace fwrite and fread with custom writing and reading functions that are consistent.
*/

Error save_neuralnet(const NeuralNet *net, const char *file) {
    log_msg(INFO, "Saving neural network %zu to file %s", net->id, file);

    if (net->num_layers == 0) {
        return init_error(INVALID_DATA, __FILE__, __LINE__, "invalid layer count trying to save to %s, network must have at least one non-input layer", file);
    } else if (net->max_layer_size == 0) {
        return init_error(INVALID_DATA, __FILE__, __LINE__, "invalid layer sizes trying to save to %s, network must have at least one neuron per layer", file);
    }
    

    pend_log(DEBUG, "Generating temporary file path");

    // Create a temporary file path in the given directory.
    char tmp_file[PATH_MAX];
    int n = snprintf(tmp_file, sizeof(tmp_file), "%s.tmpXXXXXX", file); // 6 X's for mkstemp to make it unique.

    int failed = (n < 0) || ((size_t)n >= sizeof(tmp_file));
    resolve_pend(failed);
    if (failed) {
        return init_error(ERR_STDFUN, __FILE__, __LINE__, "file path too long to save to %s", file);
    }


    pend_log(DEBUG, "Creating temporary file for %s", tmp_file);

    // Create and open temporary file with a unique name.
    int file_desc = mkstemp(tmp_file);

    failed = file_desc < 0;
    resolve_pend(failed);
    if (failed) {
        return init_error(ERR_STDFUN, __FILE__, __LINE__, "mkstemp failed to creat temp file at %s while saving to %s", file);
    }


    pend_log(DEBUG, "Opening filestream to temp file %s", tmp_file);

    // Open the temporary file using its descriptor.
    FILE *f = fdopen(file_desc, "wb");

    failed = !f;
    resolve_pend(failed);
    if (!f) {
        close(file_desc);
        unlink(tmp_file);
        return init_error(ERR_STDFUN, __FILE__, __LINE__, "fdopen error opening temporary file for %s with descriptor %d", file, file_desc);
    }

    // f is now a file stream for a temporary file with a unique name.

    // Return value, will be updated on actual error.
    Error err = ERR_OK;


    pend_log(DEBUG, "Writing network %zu header info", net->id);

    // Generate and write the network's header information to the file.
    NeuralNetHeader net_header = { MAGIC, net->num_layers, net->max_layer_size };
    size_t written = fwrite(&net_header, sizeof(net_header), 1, f);
    failed = written != 1;
    resolve_pend(failed);
    if (failed) {
        err = init_error(ERR_STDFUN, __FILE__, __LINE__, "fwrite error writing network header to %s", file);
        goto fail;
    }


    log_msg(DEBUG, "Writing NN %zu layers to temp file %s...", net->id, tmp_file);

    // Write each layer to the file stream.
    for (uint32_t l = 0; l < net->num_layers; l++) {
        Layer *layer = &(net->layers[l]);

        if (layer->input_size == 0) {
            err = init_error(INVALID_DATA, __FILE__, __LINE__, "failed to save to %s, layer %d must have at least one input neuron", file, l + 1);
            goto fail;
        } else if (layer->output_size == 0) {
            err = init_error(INVALID_DATA, __FILE__, __LINE__, "failed to save to %s, layer %d must have at least one output neuron", file, l + 1);
            goto fail;
        }


        pend_log(DEBUG, "NN %zu, layer %d: writing header", net->id, l);

        // Generate and write the header for each layer before its weight and bias values.
        LayerHeader layer_header = { layer->input_size, layer->output_size, layer->activation };
        written = fwrite(&layer_header, sizeof(layer_header), 1, f);
        failed = written != 1;
        resolve_pend(failed);
        if (failed) {
            err = init_error(ERR_STDFUN, __FILE__, __LINE__, "fwrite error writing layer header %d to %s", l + 1, file);
            goto fail;
        }

        // Compute current layer's weight count.
        uint32_t layer_numweights = layer->output_size*layer->input_size;


        pend_log(DEBUG, "NN %zu, layer %d: writing %d weights", net->id, l, layer_numweights);

        // Write the layer's weights and biases.
        written = fwrite(layer->weights, sizeof(float), layer_numweights, f);
        failed = written != layer_numweights;
        resolve_pend(failed);
        if (failed) {
            err = init_error(ERR_STDFUN, __FILE__, __LINE__, "fwrite error writing weights for layer %d to %s, wrote %zu out of %d", l + 1, file, written, layer_numweights);
            goto fail;
        }
        pend_log(DEBUG, "NN %zu, layer %d: writing %d biases", net->id, l, layer->output_size);
        written = fwrite(layer->biases, sizeof(float), layer->output_size, f);
        failed = written != layer->output_size;
        resolve_pend(failed);
        if (failed) {
            err = init_error(ERR_STDFUN, __FILE__, __LINE__, "fwrite error writing biases for layer %d to %s, wrote %zu out of %d", l + 1, file, written, layer->output_size);
            goto fail;
        }
    }

    // Ensure data is written and flushed before removing the original.
    if (fflush(f) != 0) {
        err = init_error(ERR_STDFUN, __FILE__, __LINE__, "fflush error writing to %s", file);
        goto fail;
    } else if (fsync(fileno(f)) != 0) {
        err = init_error(ERR_STDFUN, __FILE__, __LINE__, "fsync error writing to %s", file);
        goto fail;
    }

    // Close the file stream.
    if (fclose(f) != 0) {
        unlink(tmp_file);
        return init_error(ERR_STDFUN, __FILE__, __LINE__, "fclose error finalizing write to %s", file);
    }


    pend_log(DEBUG, "Renaming temp file %s to match %s", tmp_file, file);

    // Safely rename the save file to match the given file path.
    failed = rename(tmp_file, file) != 0;
    resolve_pend(failed);
    if (failed) {
        unlink(tmp_file);
        return init_error(ERR_STDFUN, __FILE__, __LINE__, "rename error moving temp file into place for %s", file);
    }

    log_msg(INFO, "Successfully saved neural network %zu to file %s", net->id, file);

    return err;

    // Failure label to close and unlink file streams/descriptors and return an error.
    fail:
        fclose(f);
        unlink(tmp_file);
        return err;
}


Error load_neuralnet(NeuralNet *net, const char *file) {
    // Assign the network a live ID and increment the global ID counter.
    net->id = next_neuralnet_id++;

    log_msg(INFO, "Loading neural network with ID %zu", net->id);


    pend_log(DEBUG, "Opening file %s...", file);

    // Fails if the file does not exist.
    FILE *f = fopen(file, "rb");
    int failed = !f;
    resolve_pend(failed);
    if (failed) {
        return init_error(ERR_STDFUN, __FILE__, __LINE__, "fopen error opening network %s", file);
    }


    pend_log(DEBUG, "NN %zu, reading header from %s", net->id, file);

    // Read the networks header information.
    NeuralNetHeader net_header;
    failed = (int)fread(&net_header, sizeof(net_header), 1, f) != 1;
    resolve_pend(failed);
    if (failed) {
        fclose(f);
        return init_error(ERR_STDFUN, __FILE__, __LINE__, "fread error reading network header from %s", file);
    }

    // Ensure this is a neural network file.
    if (net_header.magic != MAGIC) {
        fclose(f);
        return init_error(ERR_FILETYPE, __FILE__, __LINE__, "invalid file marker on %s, expected %d but got %d", file, MAGIC, net_header.magic);
    } else if (net_header.num_layers == 0) {
        fclose(f);
        return init_error(INVALID_DATA, __FILE__, __LINE__, "invalid layer count on the network %s, saved network must have at least one non-input layer", file);
    } else if (net_header.max_layer_size == 0) {
        fclose(f);
        return init_error(INVALID_DATA, __FILE__, __LINE__, "invalid layer sizes on the network %s, saved network must have at least one neuron per layer", file);
    }

    log_msg(DEBUG, "NN %zu, validated neural network file %s", net->id, file);


    // Load the header elements into the network object.
    net->num_layers = net_header.num_layers;
    net->max_layer_size = net_header.max_layer_size;

    // Allocate the layers array.
    net->layers = malloc(sizeof(Layer)*net_header.num_layers);
    if (!net->layers) {
        fclose(f);
        return init_error(ERR_ALLOC, __FILE__, __LINE__, "failed to allocate %d layer objects", net_header.num_layers);
    }

    // Load each layer.
    for (int l = 0; l < net_header.num_layers; l++) {
        pend_log(DEBUG, "NN %zu, reading layer %d", net->id, l);

        // Read the current layer header.
        LayerHeader layer_header;
        int failed = (int)fread(&layer_header, sizeof(layer_header), 1, f) != 1;
        resolve_pend(failed);
        if (failed) {
            fclose(f);
            _free_idx_layers(net->layers, l);
            return init_error(ERR_STDFUN, __FILE__, __LINE__, "fread error reading layer header %d from %s", l + 1, file);
        }

        // Load small elements of the layer into the network.
        Layer *layer = &(net->layers[l]);
        layer->input_size = layer_header.input_size;
        layer->output_size = layer_header.output_size;
        layer->activation = layer_header.activation;


        uint32_t layer_numweights = layer_header.output_size*layer_header.input_size;

        pend_log(DEBUG, "NN %zu, layer %d: allocating %d weights", net->id, l, layer_numweights);

        // Allocate the weights and biases.
        layer->weights = malloc(sizeof(float)*layer_numweights);
        failed = !layer->weights;
        resolve_pend(failed);
        if (failed) {
            fclose(f);
            _free_idx_layers(net->layers, l);
            return init_error(ERR_ALLOC, __FILE__, __LINE__, "failed to allocate weight matrix of dimensions %dx%d", layer_header.output_size, layer_header.input_size);
        }


        pend_log(DEBUG, "NN %zu, layer %d: allocating %d biases", net->id, l, layer_header.output_size);

        layer->biases = malloc(sizeof(float)*layer_header.output_size);
        failed = !layer->biases;
        resolve_pend(failed);
        if (failed) {
            fclose(f);
            free(layer->weights);
            _free_idx_layers(net->layers, l);
            return init_error(ERR_ALLOC, __FILE__, __LINE__, "failed to allocate %d biases", layer_header.output_size);
        }


        pend_log(DEBUG, "NN %zu, layer %d: loading %d weights", net->id, l, layer_numweights);

        // Read in the weight matrix and bias vector.
        size_t got = (int)fread(layer->weights, sizeof(float), layer_numweights, f);
        failed = (int)got != layer_numweights;
        resolve_pend(failed);
        if (failed) {
            fclose(f);
            _free_idx_layers(net->layers, l + 1);
            return init_error(ERR_STDFUN, __FILE__, __LINE__, "fread error reading weights for layer %d from %s, got %zu out of %d", l + 1, file, got, layer_numweights);
        }


        pend_log(DEBUG, "NN %zu, layer %d: loading %d biases", net->id, l, layer_header.output_size);

        got = (int)fread(layer->biases, sizeof(float), layer_header.output_size, f);
        failed = (int)got  != layer_header.output_size;
        resolve_pend(failed);
        if (failed) {
            fclose(f);
            _free_idx_layers(net->layers, l + 1);
            return init_error(ERR_STDFUN, __FILE__, __LINE__, "fread error reading biases for layer %d from %s, got %zu out of %d", l + 1, file, got, layer_header.output_size);
        }

        log_msg(DEBUG, "NN %zu, loaded layer data", net->id);
    }

    // Locally retrieve the input and output dimensions.
    net->input_size = net->layers[0].input_size;
    net->output_size = net->layers[net->num_layers - 1].output_size;

    fclose(f);

    log_msg(INFO, "Successfully loaded neural network %zu from file %s", net->id, file);

    return ERR_OK;
}