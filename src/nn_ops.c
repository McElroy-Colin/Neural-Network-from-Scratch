// Code file for neural network operations.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "error_handling.h"
#include "memory_utils.h"
#include "nn_obj.h"
#include "nn_ops.h"
#include "vectormath.h"


// Value representing the maximum percentage of an epoch that a batch can be during network training.
//     e.g. if `batch_size > 0.12*vector_count` would accept a batch being a size of up to 12% of the training dataset.
const float train_batch_ratio = 0.12;


float activation_dispatch(float x, LayerActivation activation) {
    switch (activation) {
        case RELU:
            return x > 0.0f ? x : 0.0f;
        case SIGMOID:
            return 1.0f / (1.0f + exp(-x));    
        default:
            throw_warning(__FILE__, __LINE__, "unrecognized activation value %d, skipping activation\n", activation);
            return x;
    }
}


float activation_deriv(float x, LayerActivation activation) {
    switch (activation) {
        case RELU:
            return x > 0.0f ? 1.0f : 0.0f;
        case SIGMOID: {
            // Note that s'(x) = s(x)(1-x(x)) for s = sigmoid
            float sig = 1.0f / (1.0f + exp(-x));
            return sig * (1.0f - sig);
        }
        default:
            throw_warning(__FILE__, __LINE__, "unrecognized activation value %d, skipping derivative\n", activation);
            return 1.0f;
    }
}


Error feed_forward(const NeuralNet *net, float *buffer1, float *buffer2) {
    if (!net) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized neural network pointer");
    } else if (!buffer1) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized first buffer");
    } else if (!buffer2) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized second buffer");
    }

    // During each iteration, buffer1 holds the previous layer's output (the input vector to start).

    for (uint32_t l = 0; l < net->num_layers; l++) {
        Layer *layer = &(net->layers[l]);
        LayerActivation activation_func = layer->activation;

        // TODO: catch the Wx + b with a try-catch using signal, setjmp with SIGSEGV.

        // Wx + b operation.
        matvec_mult(layer->weights, buffer1, layer->output_size, layer->input_size, buffer2);
        vec_add(buffer2, layer->biases, layer->output_size);

        // Activation function on each element.
        for (uint32_t i = 0; i < layer->output_size; i++) {
            buffer1[i] = activation_dispatch(buffer2[i], activation_func); // TODO: Double check this
        }
    }

    return ERR_OK;
}

/*
Shuffle the given index array in-place and split it into training and testing views.
`train_indices` will point to the start of `all_indices`, covering indices `[0, split)`.
`test_indices` will point into `all_indices` at offset `split`, covering indices `[split, num_vecs)`.
So, the caller should only free `all_indices`.

This function assumes `0 <= split <= num_vecs` and that `all_indices` has length `num_vecs`.

Parameters:
    `num_vecs`: Number of indices in `all_indices`.
    `split`: Index at which to divide the shuffled array; the first `split` elements become indices for
             the training set, the remaining `num_vecs - split` become indices for the testing set.
    `all_indices`: Preallocated array of `num_vecs` indices, shuffled in-place by this function.
    `train_indices`: Output pointer, will be set to the start of `all_indices` (training view).
    `test_indices`: Output pointer, will be set to `all_indices + split` (testing view).
*/
static void _split_dataset(
    int num_vecs,
    int split, 
    int *all_indices,
    int **train_indices, 
    int **test_indices
) { 
    // Shuffle the index array in-place using the Fisher-Yates shuffle.
    // Note, this shuffle works on successive calls to the same array.
    for (int i = num_vecs - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = all_indices[i];
        all_indices[i] = all_indices[j];
        all_indices[j] = tmp;
    }

    // Assign pointers to the relevent cutoffs of the index array.
    *train_indices = all_indices;
    *test_indices = all_indices + split;

    return;
}


// TODO: train algorithm...
Error train(
    NeuralNet *net, 
    const float *X,
    const float *Y,
    int num_vecs,
    LossGradPair loss_pair,
    float train_test_ratio,
    int batch_size,
    int num_epochs
) {
    if (!net) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized neural network pointer");
    } else if (!X) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized dataset input pointer");
    } else if (!Y) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "uninitialized dataset output pointer");
    } else if (num_vecs < 1) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "must have at least 1 vector in the dataset, given %d", num_vecs);
    } else if ((train_test_ratio <= 0.0) || (train_test_ratio >= 1.0)) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "training data top testing data ratio must be in (0,1), given %f", train_test_ratio);
    } else if (batch_size < 1) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "must have at least 1 vector per batch, given %d", batch_size);
    } else if (num_epochs < 1) {
        return init_error(INVALID_ARG, __FILE__, __LINE__, "must have at least 1 epoch, given %d", num_epochs);
    }
    
    // Compute the number of training and test vectors out of the given dataset.
    int num_train_vecs = train_test_ratio*num_vecs;
    int num_test_vecs = num_vecs - num_train_vecs;

    // Throw a warning for large batch sizes comapred to the training dataset size.
    if (batch_size > (int)(train_batch_ratio*num_train_vecs)) {
        throw_warning(__FILE__, __LINE__, "training batch size is large, should be less than %d but given %d", (int)(train_batch_ratio*num_train_vecs), batch_size);
    }

    /*
    Steps:
        separate bnatches of input and output vectors
        forward pass for each Xtrain vector, store in an allocated array
            - ideally another feed forward that caches values for back prop
        compute loss between the output array and Ytrain
        backprop algorithm, use modified activation dispatch for gradients.

        test the network after training using Xtest and Ytest
    */

    // Ceiling division to get the number of batches.
    int num_batches = (num_train_vecs + batch_size - 1) / batch_size;


    // Create an index array to allow random train/test splits between epochs.
    int *dataset_indices = malloc(sizeof(int)*num_vecs);
    if (!(*dataset_indices)) {
        return init_error(ERR_ALLOC, __FILE__, __LINE__, "failed to allocate %d integers", num_vecs);
    }
    for (int i = 0; i < num_vecs; i++) { dataset_indices[i] = i; }

    // Compute the total number of neurons in the network.
    int sum = 0;
    for (uint32_t i = 0; i < net->num_layers; i++) {
        sum += net->layers[i].output_size;
    }

    /* 
    `buffer1` and `buffer2` serve multiple purposes throughout training.
    Each can hold one batch of the largest layer in the network, i.e. a batch at any layer.
    This also means they can hold a batch of gradient vectors. Consequently, these buffers
    are reused for both cases. They are "renamed" for clarity at such points.
    */

    // Allocate a buffer to hold a batch input to each layer.
    float *buffer1 = malloc(batch_size*sizeof(float)*net->max_layer_size);
    if (!buffer1) {
        free(dataset_indices);
        return init_error(ERR_ALLOC, __FILE__, __LINE__, "failed to allocate %d floats", ((batch_size - 1)*net->output_size + net->max_layer_size));
    }

    // Allocate the second buffer to hold batch output for each layer.
    float *buffer2 = malloc(batch_size*sizeof(float)*net->max_layer_size);
    if (!buffer2) {
        free_ptrs(dataset_indices, buffer1, NULL);
        return init_error(ERR_ALLOC, __FILE__, __LINE__, "failed to allocate %d floats", net->max_layer_size);
    }

    // Each epoch is one pass through all of the dataset.
    for (int e = 0; e < num_epochs; e++) {
        int *train_indices, *test_indices;
        // Redistribute test/train portions of the dataset using index arrays.
        _split_dataset(num_vecs, num_train_vecs, dataset_indices, &train_indices, &test_indices);

        /*
        Now, `X` and `Y` can be accessed using the `train_indices` and `test_indices` index vectors.        
        So, accessing  a training input-output pair looks like 
        
                `X[train_indices[i]*net->input_size]` and `Y[train_indices[i]*net->output_size]`   for `i < num_train_vecs` 
        
        and the same for `test_indices` with `num_test_vecs`.
        This allows a unique split of the dataset for training and testing according to the given `train_test_ratio`.
        Note, only `dataset_indices` needs to be freed, not `train_indices` or `test_indices`.
        */

        // "rename" the buffers for clarity during the forward pass.
            float *activation_vals = buffer1; // `a` vectors
            float *preactivation_vals = buffer2; // `z` vectors

        // Loop through batches.
        for (int b = 0; b < num_batches; b++) { // Note, the final batch is usually smaller than `batch_size`.
            int batch_offset = b*batch_size;

            // Copy a batch of inputs into the first buffer.
            for (int i = 0; i < batch_size; i++) {
                /*
                Use `train_indices` to access a random distribution of vectors in `X`.
                When accessing random vectors from `X`, use `train_indices[batch_offset + i]`. This gives
                the vector index for the i'th training vector in `X` of the current batch. Multiply this index
                by `input_size` to skip the previous flattened input vectors in `X`.
                */
                memcpy(activation_vals + i*net->input_size, X + train_indices[batch_offset + i]*net->input_size, sizeof(float)*net->input_size);
            }

            // Perform the batch forward pass, caching specific values for back propogation.
            for (uint32_t l = 0; l < net->num_layers; l++) {
                Layer *layer = &(net->layers[l]);

                // TODO: cache values for back prop
                //  This requires storing all z_i and a_i values.
                //  So, instead of writing to buffer2, write to a large buffer for z's and a's.

                // Do X*W^T + b, where X is the previous layer's batch output.
                matrix_mult_transp(activation_vals, layer->weights, batch_size, layer->input_size, layer->output_size, preactivation_vals); // X*W^T
                matvec_add(preactivation_vals, layer->biases, batch_size, layer->output_size); // + b

                // Now, `preactivation_vals` holds a flattened batch of `z` vectors for the current layer `l`.

                // Perform the layer's activation on the full batch.
                for (uint32_t i = 0; i < batch_size*layer->output_size; i++) {
                    activation_vals[i] = activation_dispatch(preactivation_vals[i], layer->activation);
                }

                // Now, `activation_vals` holds a flattened batch of `a` vectors for the current layer `l`.
            }

            // Now, `buffer1` has the batch forward pass output.

            // Compute loss gradient vectors for the entire batch.
            float scale = 1.0f / batch_size;
            for (int i = 0; i < batch_size; i++) {
                // Access the same random indices for `Y` as were used for `X`.
                loss_pair.gradient(
                    buffer1 + i*net->output_size, 
                    Y + train_indices[batch_offset + i]*net->output_size,
                    buffer2 + i*net->output_size,
                    net->output_size);

                for (int j = 0; j < net->output_size; j++) {
                    buffer2[i*net->output_size + j] *= scale;
                }

            
                // Next, multiply buffer2 (gradient) by the last layer's activation deriv at 
            }
        }
    }

    
    free_ptrs(dataset_indices, buffer1, buffer2, NULL);
    return ERR_OK;
}