/*
 * error.c
 *
 * Error handling, modeled on the GSL error handler: all library functions
 * report errors through potsynth_error(), which calls the current error
 * handler. Unlike GSL, the default handler only prints a message to stderr
 * and does not abort, since potsynth may be running inside another program
 * (e.g. Python).
 *
 * Warnings (a call that succeeded but has something to say, e.g. a set-up
 * that did not reach its tolerance) go through potsynth_warning() to a
 * handler of their own, so that an error handler is only ever called for a
 * call that fails.
 *
 * Both handlers are global to the process, and setting one while another
 * thread reports is not synchronized: set them before threads are started.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdio.h>
#include <stdlib.h>

#include "potsynth_internal.h"

static void default_handler(const char * reason, const char * file, int line, int potsynth_errno);
static void default_warning_handler(const char * reason, const char * file, int line, int potsynth_errno);
static void no_handler(const char * reason, const char * file, int line, int potsynth_errno);

static potsynth_error_handler_t * current_handler = default_handler;
static potsynth_error_handler_t * current_warning_handler = default_warning_handler;

/*
potsynth_error()
  Report an error through the current error handler

Inputs: reason         - description of the error
        file           - source file where the error occurred
        line           - source line
        potsynth_errno - error code (POTSYNTH_Exxx)
*/

void
potsynth_error(const char * reason, const char * file, int line, int potsynth_errno)
{
  (*current_handler)(reason, file, line, potsynth_errno);
}

/*
potsynth_warning()
  Report a warning of a call that succeeds through the current warning handler

Inputs: reason         - description
        file           - source file
        line           - source line
        potsynth_errno - code of the warning (POTSYNTH_ETOL)
*/

void
potsynth_warning(const char * reason, const char * file, int line, int potsynth_errno)
{
  (*current_warning_handler)(reason, file, line, potsynth_errno);
}

/*
potsynth_set_error_handler()
  Set a new error handler

Inputs: new_handler - new handler; NULL restores the default handler, which
                      prints the error to stderr (as in GSL)

Return: previous handler
*/

potsynth_error_handler_t *
potsynth_set_error_handler(potsynth_error_handler_t * new_handler)
{
  potsynth_error_handler_t * previous = current_handler;

  current_handler = (new_handler != NULL) ? new_handler : default_handler;

  return previous;
}

/*
potsynth_set_error_handler_off()
  Disable error reporting (functions still return error codes or NULL)

Return: previous handler
*/

potsynth_error_handler_t *
potsynth_set_error_handler_off(void)
{
  return potsynth_set_error_handler(no_handler);
}

/*
potsynth_set_warning_handler()
  Set a new warning handler

Inputs: new_handler - new handler; NULL restores the default handler, which
                      prints the warning to stderr

Return: previous handler
*/

potsynth_error_handler_t *
potsynth_set_warning_handler(potsynth_error_handler_t * new_handler)
{
  potsynth_error_handler_t * previous = current_warning_handler;

  current_warning_handler = (new_handler != NULL) ? new_handler : default_warning_handler;

  return previous;
}

/*
potsynth_set_warning_handler_off()
  Disable the reporting of warnings (the information of a warning is also in
the results of the call, e.g. tol_status of potsynth_info)

Return: previous handler
*/

potsynth_error_handler_t *
potsynth_set_warning_handler_off(void)
{
  return potsynth_set_warning_handler(no_handler);
}

#define POTSYNTH_STR_(x) #x
#define POTSYNTH_STR(x) POTSYNTH_STR_(x)

/*
potsynth_version()
  Version of the library, "major.minor.patch" (POTSYNTH_VERSION_xxx of the
headers it was built from)
*/

const char *
potsynth_version(void)
{
  return POTSYNTH_STR(POTSYNTH_VERSION_MAJOR) "." POTSYNTH_STR(POTSYNTH_VERSION_MINOR) "."
         POTSYNTH_STR(POTSYNTH_VERSION_PATCH);
}

/*
potsynth_abi()
  Layout of the public structs the library was built with (POTSYNTH_ABI); a
program compares it with the POTSYNTH_ABI of the headers it was compiled with
*/

int
potsynth_abi(void)
{
  return POTSYNTH_ABI;
}

/*
potsynth_strerror()
  Return a description of an error code

Inputs: potsynth_errno - error code (POTSYNTH_xxx)
*/

const char *
potsynth_strerror(const int potsynth_errno)
{
  switch (potsynth_errno)
    {
      case POTSYNTH_SUCCESS:
        return "success";

      case POTSYNTH_EINVAL:
        return "invalid argument";

      case POTSYNTH_ENOMEM:
        return "memory allocation failed";

      case POTSYNTH_EDOM:
        return "evaluation point outside the valid domain";

      case POTSYNTH_EUNSUP:
        return "unsupported option";

      case POTSYNTH_ETOL:
        return "requested accuracy not reached";

      case POTSYNTH_EFILE:
        return "file cannot be opened, read or written, or is not valid";

      default:
        return "unknown error";
    }
}

/* print the error to stderr (does not abort) */
static void
default_handler(const char * reason, const char * file, int line, int potsynth_errno)
{
  fprintf(stderr, "potsynth: %s:%d: ERROR: %s (%s)\n", file, line, reason, potsynth_strerror(potsynth_errno));
}

/* print the warning to stderr */
static void
default_warning_handler(const char * reason, const char * file, int line, int potsynth_errno)
{
  fprintf(stderr, "potsynth: %s:%d: WARNING: %s (%s)\n", file, line, reason, potsynth_strerror(potsynth_errno));
}

static void
no_handler(const char * reason, const char * file, int line, int potsynth_errno)
{
  (void) reason;
  (void) file;
  (void) line;
  (void) potsynth_errno;
}
