#----------------------------------------------------------------
# Generated CMake target import file for configuration "None".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "clipcl::clipcl" for configuration "None"
set_property(TARGET clipcl::clipcl APPEND PROPERTY IMPORTED_CONFIGURATIONS NONE)
set_target_properties(clipcl::clipcl PROPERTIES
  IMPORTED_LOCATION_NONE "${_IMPORT_PREFIX}/lib/x86_64-linux-gnu/libclipcl.so.0.1.0"
  IMPORTED_SONAME_NONE "libclipcl.so.0"
  )

list(APPEND _cmake_import_check_targets clipcl::clipcl )
list(APPEND _cmake_import_check_files_for_clipcl::clipcl "${_IMPORT_PREFIX}/lib/x86_64-linux-gnu/libclipcl.so.0.1.0" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
