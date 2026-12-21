#include <stdio.h>

#include "activations.h"

// x should be const?
double activation_func_hst(double z, const ActivationFunc func) {
    switch (func) {
        case TEST:
            return z;
        case RELU:
            return (z > 0.0) ? z : 0.0;
        default:
            fprintf(stderr, "WARNING: No correct given activation function\n");
            return 0.0;
    }
}

double activation_grad_hst(double z, const ActivationFunc func) {
    switch (func) {
        case TEST:
            return 1.0;
        case RELU:
            return (z > 0) ? 1.0 : 0.0;
        default:
            fprintf(stderr, "WARNING: No correct given activation function\n");
            return 0.0;
    }
}

