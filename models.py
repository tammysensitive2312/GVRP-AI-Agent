from pydantic import BaseModel, Field


class GVRPPaper(BaseModel):
    """
    Flat DTO chứa thông tin trích xuất từ một bài báo GVRP.
    Tất cả các trường đều có default để tránh crash khi LLM
    không tìm thấy thông tin trong bài báo.
    """

    title: str = Field(
        default="Unknown",
        description="Full title of the research paper.",
    )
    authors: list[str] = Field(
        default_factory=list,
        description="List of author full names as they appear in the paper.",
    )
    year: int = Field(
        default=0,
        description="Publication year as a 4-digit integer (e.g. 2023).",
    )
    objective_function: str = Field(
        default="Not found",
        description=(
            "Description of the mathematical objective function. "
            "Preserve LaTeX notation for formulas, e.g. $\\min \\sum_{i,j} c_{ij} x_{ij}$."
        ),
    )
    constraints: list[str] = Field(
        default_factory=list,
        description=(
            "List of constraints as short descriptive strings. "
            "Each item is one constraint, e.g. 'Vehicle capacity <= Q', "
            "'Time window [a_i, b_i] must be respected'."
        ),
    )
    algorithm_name: str = Field(
        default="Not found",
        description=(
            "Name of the main algorithm or method proposed, "
            "e.g. 'Adaptive Large Neighborhood Search (ALNS)', 'Tabu Search', 'Branch and Price'."
        ),
    )
    vehicle_type: str = Field(
        default="Not specified",
        description=(
            "Type of vehicle used in the problem, "
            "e.g. 'Electric Vehicle (EV)', 'Hybrid', 'Compressed Natural Gas (CNG)', 'Conventional'."
        ),
    )
    libraries_and_solvers: list[str] = Field(
        default_factory=list,
        description=(
            "Open-source libraries, routing engines, or commercial solvers mentioned by the authors, "
            "e.g. 'Jsprit', 'GraphHopper', 'CPLEX', 'Gurobi', 'OR-Tools'. "
            "Return empty list if none are mentioned."
        ),
    )
    benchmark_dataset: str = Field(
        default="Not specified",
        description=(
            "Name of the benchmark dataset used for experiments, "
            "e.g. 'Solomon (1987)', 'Gehring & Homberger', 'Christofides'. "
            "Return 'Not specified' if not mentioned."
        ),
    )