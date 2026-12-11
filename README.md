## Prerequisites

Before running the program, make sure you have:
1. **Microsoft MPI (MS-MPI)** installed on your Windows machine.
2. Built the Visual Studio solution using the **Release** configuration and **x64** platform (this generates the `.exe` file in the `x64\Release\` folder).

## How to Run

1. Open **Command Prompt (CMD)** or **PowerShell** in the root directory of this project (the folder containing the `x64` directory).
2. Run the following command:

```powershell
mpiexec -n 2 ".\x64\Release\Conjugate Gradient Method.exe"
```

### Command Breakdown

* `mpiexec`: The MPI execution launcher used to start parallel processes.
* `-n 2`: Specifies the number of MPI processes to run (in this case, **2** processes; you can change `2` to another number depending on your CPU cores).
* `".\x64\Release\Conjugate Gradient Method.exe"`: The relative path to the compiled executable file. The quotation marks (`"..."`) are required because the filename contains spaces.
