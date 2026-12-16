# Corpus documental

Estos **57 PDF** forman la documentación interna de **Papel Infinito S.A.**, una empresa **ficticia** creada para probar el sistema. Los empleados llevan nombres de personajes de la serie *The Office*. **Todos los datos son inventados**: nombres, sueldos, correos, clientes y cifras.

| Carpeta | Documentos | Contenido |
|---|---|---|
| `pdfs/CVs_Empleados/` | 14 | Currículum de cada empleado |
| `pdfs/Contratos/` | 12 | Contrato laboral con puesto, sueldo y condiciones |
| `pdfs/Proyectos_Empresa/` | 8 | Fichas de los proyectos de la empresa |
| `pdfs/Documentacion_Corporativa/` | 23 | Información corporativa, organigrama, políticas, procesos e informes (KPI, riesgos, presupuesto, plan estratégico…) |

## Cómo los usa el sistema

- `python -m src.ingest` lee **todo lo que haya en `data/pdfs/`**, incluidas las subcarpetas. La carpeta de cada PDF se guarda como su categoría.
- Para usar tus propios documentos, cópialos aquí y ejecuta `python -m src.ingest --sync`, o apunta la variable `DATA_DIR` a otra carpeta.
- También se pueden subir PDF desde la web. Esos solo se usan durante la sesión y se borran al reiniciar el servidor.
