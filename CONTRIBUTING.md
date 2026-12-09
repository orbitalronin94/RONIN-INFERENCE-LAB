# Contributing to RoninCPU / Contribuir a RoninCPU

[English](#english) · [Castellano](#castellano)

## English

Contributions are welcome, especially correctness tests, CPU portability, benchmark methodology, documentation and kernel improvements.

### Before opening a PR

- Explain the problem and the intended change.
- Include a test or reproducible benchmark.
- State CPU model, ISA, OS, compiler and complete flags.
- Preserve a scalar/reference path where applicable.
- Compare optimized arithmetic against an independent canonical reference, not only another implementation in this repository.
- Report median, p90, repetitions, warmups and checksums.
- Label microkernel results as microkernel results. Do not claim end-to-end inference gains without a full model benchmark.
- Include failures and limitations.

### Licensing

Only submit work you have the right to contribute. Accepted contributions to the core are distributed under the repository's MIT License unless a separate written agreement is in place. This repository does not currently require a CLA and does not claim automatic relicensing rights over external contributions. A future dual-licensing program would require explicit contributor authorization before accepting contributions under that program. Do not submit code or assets whose license is incompatible with the project. Identify third-party code with its source and license.

## Castellano

Se agradecen especialmente las contribuciones de pruebas de corrección, portabilidad CPU, metodología de benchmarks, documentación y mejoras de kernels.

### Antes de abrir un PR

- Explica el problema y el cambio propuesto.
- Incluye una prueba o benchmark reproducible.
- Indica modelo de CPU, ISA, sistema operativo, compilador y flags completos.
- Conserva una ruta escalar/de referencia cuando corresponda.
- Compara la aritmética optimizada contra una referencia canónica independiente, no solo contra otra implementación de este repositorio.
- Informa de mediana, p90, repeticiones, calentamientos y checksums.
- Etiqueta los resultados de microkernels como tales. No afirmes mejoras de inferencia integral sin un benchmark de modelo completo.
- Incluye fallos y limitaciones.

### Licencias

Envía únicamente trabajo que tengas derecho a aportar. Las contribuciones aceptadas al núcleo se distribuyen bajo la licencia MIT del repositorio, salvo que exista otro acuerdo escrito. Este repositorio no exige actualmente un CLA ni afirma tener derechos automáticos para relicenciar contribuciones externas. Un futuro programa de doble licencia requeriría autorización explícita de los contribuidores antes de aceptar aportaciones bajo ese programa. No envíes código o assets con licencias incompatibles con el proyecto. Identifica el código de terceros con su procedencia y licencia.
