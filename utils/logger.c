

#include <stdarg.h>
#include <stdio.h>

#include "logger.h"


// Global log toggle object dictating what types of things are logged.
static LogToggles global_log_toggles = {
    .debug   = 0,
    .info    = 1,
    .error   = 1,
    .warning = 1
};


// Global log file stream to print to.
static FILE *global_log_stream = NULL;


void set_logger(LogToggles toggles, FILE *fstream) {
    // Assign log toggle values to global log toggles.
    global_log_toggles.debug = toggles.debug;
    global_log_toggles.info = toggles.info;
    global_log_toggles.error = toggles.error;
    global_log_toggles.warning = toggles.warning;

    // Set global log file stream.
    global_log_stream = fstream;
    return;
}


void toggle_logtype(LogType type, int toggle) {
    // Normalize true boolean value
    if (toggle) {
        toggle = 1;
    }

    switch (type) {
        case DEBUG:
        case _DEBUG_PEND:
            global_log_toggles.debug = toggle;
            return;
        case INFO:
            global_log_toggles.info = toggle;
            return;
        case ERROR:
            global_log_toggles.error = toggle;
            return;
        case WARNING:
            global_log_toggles.warning = toggle;
            return;
        case LOGGER:
            if (!toggle) {
                log_msg(LOGGER, "Self logs cannot be toggled off");
            }
            return;
        default:
            log_msg(LOGGER, "Unrecognized log type during toggle: %d", type);
            return;
    }
}


void set_log_stream(FILE *fstream) {
    global_log_stream = fstream;
    return;
}


// Return a prefix string based on the given log type.
static const char* log_msg_prefix(LogType type) {
    switch (type) {
        case DEBUG:
        case _DEBUG_PEND:
            return "<DEBUG>   ";
        case INFO:
            return "<INFO>    ";
        case ERROR:
            return "<ERROR>   ";
        case WARNING:
            return "<WARNING> ";
        case LOGGER:
            return "<LOGGER>  ";
        default:
            log_msg(LOGGER, "Unrecognized log type during log construction: %d", type);
            return "<UNKNOWN> ";
    }
}


// Return the value of the global log toggle for the given log type.
static int toggled(LogType type) {
    switch (type) {
        case DEBUG:
        case _DEBUG_PEND:
            return global_log_toggles.debug;
        case INFO:
            return global_log_toggles.info;
        case ERROR:
            return global_log_toggles.error;
        case WARNING:
            return global_log_toggles.warning;
        case LOGGER:
            return global_log_toggles.warning;
        default:
            // Unrecognized type is handled during message prefix
            return 1;
    }
}


void log_msg(LogType type, const char *msg, ...) {
    // Only log messages to a logger that is initialized for the given type.
    if ((!global_log_stream) || (!toggled(type))) {
        return;
    }

    // Print the log message prefix.
    fputs(log_msg_prefix(type), global_log_stream);

    // Construct/log the given message.

    // Begin traversal through the `VA_ARGS`.
    va_list msg_args;
    va_start(msg_args, msg);

    // Warnings and errors are logged with their file and line.
    // So, `msg` is actually the file and line prefix string, while the true message is a variadic argument.
    if (type == WARNING) { 
        // The first two `VA_ARGS` are the file and line. The third onward contain the message and its arguments.
        // `msg` is the file and line prefix in this case. Extract the file and line first.
        const char *file = va_arg(msg_args, const char*);
        fprintf(global_log_stream, msg, file, va_arg(msg_args, int));

        // Then use the true message and its variadic arguments
        const char *true_msg = va_arg(msg_args, const char*);
        vfprintf(global_log_stream, true_msg, msg_args);
    } else if (type == ERROR) {
        // The first three `VA_ARGS` are the file, line, and error code. Subsequent arguments are the message.
        const char *file = va_arg(msg_args, const char*);
        int line = va_arg(msg_args, int);
        // `msg` is the file and line prefix in this case.
        fprintf(global_log_stream, msg, file, line, va_arg(msg_args, int));

        const char *true_msg = va_arg(msg_args, const char*);
        vfprintf(global_log_stream, true_msg, msg_args);
    // Non-warnings/errors just use the message and its variadic arguments.s
    } else {
        vfprintf(global_log_stream, msg, msg_args);
    }

    va_end(msg_args);

    // Debug logs pend until they are resolved after the operation is complete.
    if (type == _DEBUG_PEND) {
        fputs("... ", global_log_stream);
    } else {
        fputs("\n", global_log_stream);
    }
    
    return;
}


// Resolve a pending debug log.
void log_resolve(int failed) {
    // Only debug logs are pending.
    if (!global_log_toggles.debug) {
        return;
    }

    if (failed) {
        fputs("FAILED\n", global_log_stream);       
    } else {
        fputs("ok\n", global_log_stream);
    }
}