

#ifndef LOGGER_H
#define LOGGER_H

#include <stdio.h>


// Assemble and print the given warning message.
#define LOG_WARNING(msg, ...) \
    log_msg(WARNING, "[%s:%d]\n          Warning Message: ", __FILE__, __LINE__, msg, __VA_ARGS__)


// Types of logs
typedef enum { 
    DEBUG         = 5,   // debug information
    _DEBUG_PEND   = 4,   // special debug info that must be updated after the operation
    INFO          = 3,   // execution information
    WARNING       = 2,   // warning messages that do not stop execution
    ERROR         = 1,   // only error output
    LOGGER        = 0    // logs related to the logger itself
} LogType;


// Object for log toggles.
typedef struct {
    int debug;
    int info;
    int error;
    int warning;
} LogToggles;


// Toggle global log types to their value in the `toggles` object and assign the global filestream.
void set_logger(LogToggles toggles, FILE *fstream);


// Toggle the given log `type` on or off based on boolean value `toggle`.
// `LOGGER` type cannot be toggle off.
void toggle_logtype(LogType type, int toggle);


// Sets the global I/O stream for the logger.
void set_log_stream(FILE *fstream);


/*
Print the given log messasge of the given type to the global log file stream.
Variadic arguments are used to construct the message.
For `WARNING` and `ERROR` the log should include the source file and line number:
    Pass `msg` as a prefix containing the file and line number, then the first two
    variadic arguments as the file and line number. For `ERROR`, the third variadic
    argument should be the error code. Subsequent variadic arguments should be the message, then
    its own format specified arguments.

    The `LOG_WARNING` macro handles this for warnings. Similarly, `throw_error` in `error_handling` handles errors.
*/
void log_msg(LogType type, const char *msg, ...);


// Append a resolution message to pending debug logs based on boolean `failed`.
void log_resolve(int failed);

#endif