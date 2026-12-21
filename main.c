#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "debug.h"
#include "error_handling.h"
#include "logger.h"
#include "memory_utils.h"
#include "nn_obj.h"
#include "nn_ops.h"


int main() {
    LogToggles log_toggles = {
        .debug = 1,
        .info = 1,
        .error = 1,
        .warning = 1
    };
    set_logger(log_toggles, stdout);

    #define layercount 5

    uint32_t layers[layercount] = {
        4, 6, 3, 2, 53215632875628756285
    };

    LayerActivation acts[layercount] = {
        RELU, RELU, RELU, RELU, RELU
    };

    LOG_WARNING("test warning msg %d", 45);

    NeuralNet net;
    Error err = init_neuralnet(layers, acts, layercount, &net);
    if (err.code) {
        throw_error(&err);
    }
    free_neuralnet(&net);

    return 0;
}