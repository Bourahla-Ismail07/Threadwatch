@echo off
rem Opens the Threadwatch shell (tw.exe) in its own window, from the folder this file is in.
rem Double-click it, or run it from any terminal.
start "Threadwatch" /D "%~dp0" cmd /k tw.exe shell
