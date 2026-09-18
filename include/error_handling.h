// Header file for error handling utilities.

#ifndef ERROR_HANDLING_H
#define ERROR_HANDLING_H

// Maximum character length for error messages.
#define ERROR_MSG_LENGTH 256


// Status codes for error handling.
typedef enum {
    // No error. Must be set to 0.
    OK = 0,
    
    // Invalid function argument.
    INVALID_ARG = 1,

    // Reading/writing data that is invalid for usage.
    INVALID_DATA = 2,

    // Memory allocation error.
    ERR_ALLOC = 3,

    // C standard library function failure.
    ERR_STDFUN = 4,

    // Reading formatted data from an incorrectly formatted file.
    ERR_FILETYPE = 5
} Status;

// Error object containing a status code, message, file, and line information.
typedef struct {
    Status code;
    char message[ERROR_MSG_LENGTH + 1]; // add a byte for the null terminator
    const char *file;
    int line;
} Error;


/*
Print the given warning message from the given file and line number.
Assemble the warning message using format specifiers and variadic arguments.

Parameters:
    `file`: Source file name that the warning occurred in.
    `line`: line number that the warning occurred in.
    `message`: String error message with optional format specifiers as variadic parameters.
                   e.g. throw_warning("main.c", 6, "Unknown name %s, bypassing...", "unknown")
*/
void throw_warning(const char *file, int line, const char *message, ...);


/*
Create and return an error object.
This function assumes that `file` and `message` are not NULL, and that `message` is formatted correctly.

Parameters:
    `code`: Status value representing the category of error.
    `file`: Source file name that the error occurred in.
    `line`: Line number that the error occurred in.
    `message`: String error message with optional format specifiers as variadic parameters.
                   e.g. init_error(0, "main.c", 6, "Invalid username: %s", "user123")
               Composited message must have less than `ERROR_MSG_LENGTH` characters, specified in `include/error_handling.h`

Prints a warning to `stderr` if the composited error message is too long and truncates the message.
Returns the constructed error object.
*/
Error init_error(Status code, const char *file, int line, const char *message, ...);


// Default success error object.
extern const Error ERR_OK;


// Display the given error and exit the program.
void throw_error(const Error *err);


#endif