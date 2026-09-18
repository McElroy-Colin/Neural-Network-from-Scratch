// Code file for error handling utilities.

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "error_handling.h"


// Message constants
static const char *const WARNING_STR = "<WARNING>";
static const char *const ERROR_STR = "<ERROR>";


void throw_warning(const char *file, int line, const char *message, ...) {
    
    fprintf(stderr, "%s [%s:%d]\nmsg: ", WARNING_STR, file, line);
    
    va_list args;
    va_start(args, message);
    int msg_length = vfprintf(stderr, message, args);
    va_end(args);

    fprintf(stderr, "\n");
    return;
}


Error init_error(Status code, const char *file, int line,  const char *message, ...) {
    Error err;

    err.code = code;
    err.file = file;
    err.line = line;
    
    va_list args;
    va_start(args, message);
    int msg_length = vsnprintf(err.message, sizeof(err.message), message, args);
    va_end(args);

    // Check if vsnprintf truncated due to lack of space. >= since it doesn't count the null-terminator.
    if (msg_length >= (int)sizeof(err.message)) {
        throw_warning(__FILE__, __LINE__, "error message truncated (maximum %d chars, got %d)\n", ERROR_MSG_LENGTH, msg_length);
    }

    return err;
}


const Error ERR_OK = {
    .code = OK,
    .message = "",
    .file = NULL,
    .line = 0
};


void throw_error(const Error *err) {
    fprintf(stderr, "%s [%s:%d]\nError Code %d: %s\n", ERROR_STR, err->file, err->line, err->code, err->message);
    exit(EXIT_FAILURE);
}