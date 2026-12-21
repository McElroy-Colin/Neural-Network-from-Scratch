// Code file for error handling utilities.

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "error_handling.h"
#include "logger.h"


const Error ERR_OK = {
    .code = OK,
    .message = "",
    .file = NULL,
    .line = 0
};


Error init_error(ErrorCode code, const char *file, int line,  const char *message, ...) {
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
        LOG_WARNING("error message truncated (maximum %d chars, got %d)\n", ERROR_MSG_LENGTH, msg_length);
    }

    return err;
}


void throw_error(const Error *err) {
    log_msg(ERROR, "[%s:%d]\n          Error Code %d: ", err->file, err->line, err->code, err->message);
    exit(EXIT_FAILURE);
}