"""
Tests pour le module prompt_engineering.
"""

import pytest
from src.prompt_engineering import Prompt, PromptEngineer


class TestPrompt:
    """Tests pour la classe Prompt."""

    def test_prompt_creation(self):
        """Test de création d'un prompt."""
        text = "Créer une histoire sur l'intelligence artificielle."
        prompt = Prompt(text)

        assert prompt.base_text == text
        assert len(prompt.concepts) == 0
        assert len(prompt.metadata) == 0

    def test_add_concept(self):
        """Test d'ajout de concepts."""
        prompt = Prompt("Test prompt")
        prompt.add_concept("IA", 2.0)
        prompt.add_concept("créativité", 1.5)

        assert prompt.concepts["IA"] == 2.0
        assert prompt.concepts["créativité"] == 1.5
        assert len(prompt.concepts) == 2

    def test_get_weighted_prompt_simple(self):
        """Test de génération de prompt pondéré simple."""
        prompt = Prompt("Test prompt")
        prompt.add_concept("IA", 2.0)

        # Pour l'instant, retourne le texte de base
        weighted = prompt.get_weighted_prompt("simple")
        assert weighted == prompt.base_text

    def test_get_weighted_prompt_invalid_method(self):
        """Test avec une méthode invalide."""
        prompt = Prompt("Test prompt")

        with pytest.raises(ValueError):
            prompt.get_weighted_prompt("invalid_method")

    def test_str_representation(self):
        """Test de la représentation string."""
        prompt = Prompt("Ceci est un test de prompt très long pour vérifier la troncature.")
        str_repr = str(prompt)

        assert "Prompt:" in str_repr
        assert "..." in str_repr
        assert "0 concepts" in str_repr


class TestPromptEngineer:
    """Tests pour la classe PromptEngineer."""

    def test_engineer_creation(self):
        """Test de création d'un ingénieur de prompt."""
        engineer = PromptEngineer()
        assert len(engineer.prompts) == 0

    def test_create_prompt(self):
        """Test de création de prompt via l'ingénieur."""
        engineer = PromptEngineer()
        text = "Nouveau prompt de test"
        prompt = engineer.create_prompt(text)

        assert isinstance(prompt, Prompt)
        assert prompt.base_text == text
        assert len(engineer.prompts) == 1
        assert engineer.prompts[0] == prompt

    def test_analyze_concepts(self):
        """Test d'analyse de concepts."""
        engineer = PromptEngineer()
        prompt = Prompt("Test prompt")

        # Pour l'instant, retourne un dict vide
        concepts = engineer.analyze_concepts(prompt)
        assert isinstance(concepts, dict)
        assert len(concepts) == 0

    def test_optimize_weights(self):
        """Test d'optimisation des poids."""
        engineer = PromptEngineer()
        prompt = Prompt("Test prompt")
        prompt.add_concept("test", 1.0)

        # Pour l'instant, retourne le même prompt
        optimized = engineer.optimize_weights(prompt)
        assert optimized == prompt
