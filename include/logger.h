

#ifndef LOGGER_H
#define LOGGER_H

#include <stdio.h>


// Assemble anf print the given warning message.
#define LOG_WARNING(msg, ...) \
    log_msg(WARNING, "[%s:%d]\n          Warning Message: ", __FILE__, __LINE__, msg, __VA_ARGS__)


// Levels of severity for logging. Each subsequent
// log level logs all levels before (below) it.
typedef enum { 
    DEBUG         = 5,   // debug information
    _DEBUG_PEND   = 4,   // special debug info that must be updated after the operation
    INFO          = 3,   // execution information
    WARNING       = 2,   // warning messages that do not stop execution
    ERROR         = 1,   // only error output
    LOGGER        = 0    // logs related to the logger itself
} LogType;


// Global object for log toggles.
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

*/
void log_msg(LogType level, const char *msg, ...);


// 
void log_resolve(int ok);

#endif